# File formats and compatibility

[Documentation](README.md) · [Quickstart](quickstart.md) · [Known limitations](limitations.md)

Epzero writes eight kinds of native file. Each starts with an 8-byte magic string and, except the text index, a
version number.

| File | Written by | Magic | Versions |
|---|---|---|---|
| Index snapshot | `Index.save`, `HnswIndex::save` | `EPZRHNSW` (`ORYXHNSW` before the rename, still read) | 1-5 |
| Metadata | `Metadata.save`, `MetadataIndex::save` | `EPZRMETA` | 1-2 |
| Text index | `TextIndex.save` | `EPZRTXT1`, `EPZRTXT2` (`ORYXTXT1` still read) | 1-2 |
| Sparse index | `SparseIndex.save`, `SparseIndex::save` | `EPZRSPRS` | 1 |
| Multi-vector index | `MultiVectorIndex.save`, `MultiVectorIndex::save` | `EPZRMVEC` | 1 |
| Binary index | `BinaryIndex.save`, `BinaryIndex::save` | `EPZRBINX` | 1 |
| Database | `Database` directory: `wal.log`, `CHECKPOINT` and `snapshot-<lsn>.epzero` (an index snapshot) | per record CRC32C | 1 |
| Durable collection | `Collection.open` directory: `Database` WAL + `docs.wal` (CRC32-framed document/text/metadata/sidecar journal) + atomic checkpoints | per record CRC32C / CRC32 | 1 |

The Python `ir.Collection` also has a versioned JSON manifest that groups existing index and text
files with document IDs into a single snapshot; it does not change their native formats.

## The promise

1. **A newer Epzero reads every file an older one wrote.** Old versions are never dropped.
2. **A file is written in the oldest version that can hold it.** An index that uses nothing newer is still
   written as version 2, so older releases keep reading it. Version 3 is written only by indexes that walk
   on principal directions, and version 5 only by indexes with a saved profile (from `epzero.build`,
   `recalibrate`, or `set_profile`) or 16-bit vectors. Version 4 is read but no longer written.
3. **A file a release can't read is refused, never misread.** An unknown version, magic, storage flag or
   enum value is an error, and so is a header that claims more than the file holds.
4. **Loading untrusted files is safe.** Every count is checked against the file size before anything is
   allocated, every graph link is checked to name a node on that link's layer, and `max_bytes` caps what
   loading may allocate. The loaders are fuzzed in CI.

## Index snapshot versions

| Version | Since | Adds |
|---|---|---|
| 1 | before 0.2 | Full-precision vectors and the graph |
| 2 | 0.2 | Quantization (8-bit and RaBitQ) and tombstones |
| 3 | 0.4 | Principal directions (`nav_dim`) and their basis |
| 4 | 0.4 | The `IndexProfile`: the default search settings, how the index was built, the reason for each choice, and the prefetch setting with the machine it was timed on |
| 5 | 0.5 | A storage-flags byte (bit 0: 16-bit full vectors), and in the profile the size the search was calibrated at and the variance the principal directions held. Since 1.2.0, `Quantization::RaBitQ` also supports 4-bit Extended RaBitQ (`code_bits=4`, `keep_vectors=false`) within the existing versioned quantizer state and node record layout |

The layout is little-endian and doesn't depend on in-memory padding: a header (dimension, metric,
capacity, M, efConstruction, seed, quantization, whether full vectors are kept, then version 3's
`nav_dim`, version 5's flags, and the profile from version 4), the node count, the entry point and the tombstone count, the
quantizer's state, and then each node's record (codes or vector, layer-0 links, label, level, tombstone,
upper-layer links, and the full-precision copy when kept). Prefetch settings are machine-specific: a
loaded index applies its saved one only on the same kind of CPU (`epzero.machine()`).

## Text index versions

The text index's version is the last character of its magic string.

| Version | Since | Adds |
|---|---|---|
| 1 | before 0.5 | k1 and b, then each live document's label, length and (term, count) pairs |
| 2 | 0.5 / 1.2.1 | A stemmer byte after b (1: Porter). Written only by indexes that stem; version 1 files were written without stemming and load with `stemmer="none"`, so their terms still match their queries. Since 1.2.1, `TextIndex` also supports UTF-8 Latin/Cyrillic case-folding, overlapping CJK bigrams, positional `"phrase"` matching, `prefix*` wildcards, and bounded Damerau-Levenshtein fuzzy `term~` queries while remaining wire-compatible with v1/v2 snapshots |

## Metadata versions (`EPZRMETA`)

| Version | Since | Adds |
|---|---|---|
| 1 | 0.5 | Scalar typed fields per label (`Integer`, `Decimal`, `Text`, `Boolean`) |
| 2 | 1.2 | Array fields (`TextArray`, `IntArray`), `Geo` coordinates (`lat`, `lon`), and the list of fields with opt-in 3-gram substring indexing enabled. Written only when v2 field types or trigram indexes are present; older scalar-only stores remain v1 |

## Multi-modal index formats (since 1.2)

- **Sparse index (`EPZRSPRS`, v1):** Header with magic, version, live document count and total postings count, followed by each live document's label and canonicalized sorted `(uint32_t dim, float weight)` pairs. On load, inverted posting lists and Block-Max WAND block upper bounds are rebuilt in memory.
- **Multi-vector index (`EPZRMVEC`, v1):** Header with magic, version, token dimension, metric (`Cosine` or `InnerProduct`), `quantize_sq8` flag and document count, followed by per-document label, token count, centroid vector, and either FP32 token vectors or per-token SQ8 quantized codes + scale/offset.
- **Binary index (`EPZRBINX`, v1):** Header with magic, version, bit dimension (`dim_bits`), `M`, `efConstruction`, `seed`, element count, entry point and max level, followed by each node's label, tombstone flag, bit-packed 64-bit Hamming words, and HNSW adjacency lists per layer.

## Collection snapshots

`ir.Collection.save` writes a new `generation-<32 lowercase hex digits>/` directory containing
`vectors.epzero`, `ids.json`, and optionally `text.epzero`. It then atomically replaces
`collection.json` in the collection folder with a UTF-8 JSON manifest:

```json
{"version": 2, "generation": "generation-0123456789abcdef0123456789abcdef", "text": true}
```

Version 2 writes only live native labels and their document IDs in `ids.json`, plus the next
label to allocate:

```json
{"next_label": 11, "documents": [[0, "first"], [9, "tenth"]]}
```

The counter reserves every attempted insertion, including failed batches. Labels below it are
never reused within the committed collection history. Both labels and the counter must be integers
(not booleans); labels are nonnegative and smaller than `next_label`. Usable labels are below 2^63;
an exhausted counter may equal 2^63, and further nonempty insertions fail before mutation. Document
IDs and live labels must be unique. Unknown metadata fields, duplicate JSON object fields and
malformed pairs are rejected. Load also verifies live-label membership in both native components,
their counts, and that the counter is not behind the native physical insertion count. The counter
remains the authoritative reservation history beyond the native graph's surviving information;
this validation is not authentication against deliberate, internally consistent file edits.

Version 1 uses a dense `ids.json` array indexed by label, with `null` for retired labels. Both
version-1 snapshots and manifest-free legacy folders remain readable; the next counter is the
array length. Their next save writes version 2, preserving the old files. Migration initially
parses the old array, so its one-time peak memory still depends on the old history. New in-memory
maps and version-2 metadata contain only live entries. The counter and encoded live labels grow
in digit length, bounded by the int64 label range, rather than adding one slot per replacement.
The sparse representation has greater per-live-entry overhead than the dense array; it is not
claimed to reduce metadata for a collection whose labels are all still live.
Readers that support only version 1 reject version 2; releases that ignore manifests can only
see a retained legacy snapshot. Use the current collection reader after upgrading.

The manifest is the commit point. Readers read it once and load only that generation. A save that
fails before publication leaves the previous snapshot readable; an error after publication can mean
the complete new snapshot is already visible. An interrupted first save has no committed snapshot.
Files are flushed before publication. POSIX directory entries are also fsynced; Windows guarantees
here cover process interruption, not power-loss durability. Collection wrapper operations on one
object are serialized by a reentrant lock. Direct access to its native `index` or `text` objects
requires caller coordination. This is snapshot persistence, not a document WAL.

Loaders reject unknown manifest versions, invalid generation names, non-boolean text flags, invalid
or duplicate document IDs, and inconsistent live-document counts. A missing committed component is
an error: readers do not silently fall back to a different generation. When no manifest exists,
the legacy layout (`vectors.epzero`, optional `text.epzero`, and `ids.json` directly in the folder)
is still readable. Saving a legacy collection creates a manifest without altering those legacy files.
Native vector and text file versions are unchanged by this metadata migration. Compatibility tests
include native components and a legacy ID array written by the released PyPI 0.6.0 package; a
separately disclosed version-1 manifest fixture wraps those same release-written components.

Loads acquire an OS lock on `.collection.lock` until all components have loaded. On POSIX readers
share a lock, while saves and cleanup acquire an exclusive lock. Windows CRT locking serializes
readers as well as writers ([Microsoft's locking constants](https://learn.microsoft.com/en-us/cpp/c-runtime-library/locking-constants)).
Never delete or replace this lock file while the folder
is in use. These locks coordinate cooperating processes using this implementation; older releases
and external filesystem tools do not participate. Existing lock files permit read-only loading;
legacy folders without one need write access on first use to initialize it. Windows lock contention
can raise an error after roughly ten seconds. Filesystem locking and atomic replacement must be
supported by the storage system; network filesystem behavior has not been validated.

Each save retains older and unfinished generations and needs space for another full snapshot.
`Collection.snapshot_inventory(folder)` reports their sizes. `Collection.prune_snapshots(folder,
keep=2)` previews deletion by default; pass `dry_run=False` to apply it. Cleanup always preserves
the committed generation and retains the newest `keep-1` unreferenced generations by modification
time. Unreferenced generations can be incomplete, so retention is not a history of successful
commits. Cleanup rejects linked directories, unexpected children and missing current components
before deleting anything. Legacy files and temporary manifests remain untouched. A partial cleanup
failure can leave an incomplete old generation; it does not delete the committed one. This is
structural validation, not a checksum audit of native snapshot contents.

Separate loaded Collection objects do not share document state: saving stale objects remains
last-writer-wins. The `epzero-collection upsert/remove` commands hold one exclusive folder lock
across load, update and publication to prevent this race between cooperating CLI writers. Archive
the committed manifest and its referenced generation together. Native index and text formats are
unchanged; tests cover publication failure, process exit, cross-process locking and retention.

`Collection.compact` rebuilds the native graph without tombstones while preserving external labels,
live document mappings, the reservation counter and keyword index. The new graph replaces the in-memory graph only after
construction and count checks succeed. Saving it uses the same generation publication protocol;
no native format version changes. The CLI holds the folder lock across load, compaction and publication.
Compaction retains native capacity by default and always retains the historical reservation counter.
With `shrink_capacity=True` (`compact --shrink-capacity` in the CLI), the replacement reserves
max(1, live document count) native slots. It can change approximate results and temporarily holds
both native graphs. It does not delete old snapshot generations.
It also rebuilds the Python label dictionaries to release excess hash-table capacity from a
previously larger live population. This does not establish bounded total process memory or text
vocabulary storage under arbitrary churn. Compaction now also rebuilds the text index from live
postings, preserving BM25 options, term frequencies, document lengths and labels without needing
the original text. Dead vocabulary and posting allocations are released. The text index's existing
automatic cleanup trigger (at least 1,024 document slots and a dead-document majority) also uses
this rebuild. Native text file versions and serialized content semantics are unchanged: the existing
format already writes only live documents and their terms. Allocator behavior may retain released
memory in process RSS. Rebuilds still require temporary space for old and new structures.

## Changing a format

A pull request that changes what is written must:

- bump the version, and write the new version only when the new content is present;
- keep reading every older version, with a test that loads a file a release actually wrote (as
  `engine/tests/data/v4-from-0.4.0.epzero`, written by 0.4.0 from PyPI);
- validate every new field on load (range, size against the file, enum values);
- extend the fuzz seed corpus (`engine/fuzz/make_seeds.cpp`) with a file in the new version;
- update this page.

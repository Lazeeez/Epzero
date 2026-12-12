# Deploying and upgrading a local Collection

Epzero supports an embedded document collection, a snapshot CLI and a local REST server. The
document write and upgrade behavior described here applies to OSS 1.2.2.

## Concurrency and persistence

Use `Collection.build()` and `save()` when a whole saved generation is the unit you want to publish.
CLI writers lock the load/update/publish operation. In Python, `save(folder, if_unmodified=True)`
detects another writer publishing a newer generation.

Use `Collection.open(folder, dim=..., sync="always")` for incremental document writes. Hold one
Collection handle per folder. The native Database journals vectors, and the document journal records
which labels and modalities belong to each document. REST uses the same write path. Validation errors
leave the preceding document visible. A storage error can explicitly report a committed change or an
uncertain outcome. Close and reopen the folder, then read the affected IDs before retrying. REST uses
HTTP 500 for journal I/O errors. Clients needing exactly-once retries still need request identifiers.
Close the Collection before moving its folder. A separately retained `collection.index` also owns
the native vector journal and should be released before moving or deleting the folder on Windows.

## Upgrading a 1.2.1 REST folder

1. Stop the old writer and copy the entire collection folder to a backup, including `vectors/`,
   both journals and the snapshots. Use a separate working copy for a trial upgrade.
2. In the upgraded library, open that copy by its collection folder name. The first open imports the
   valid prefix of `sidecars.wal`, drops sidecar entries for retired document labels and publishes the
   modality settings in `durable.json`. Both the Python and REST entry points do this. The importer
   scans stored sidecar labels and writes new snapshots, so allow time and free disk space on first open.
3. Inspect the recovery report, compare the count with the application and run a known query for each
   modality. With the default sync mode, a single replacement records all supplied modalities together.

   ```python
   from epzero import Collection

   with Collection.open("trial-copy/docs") as docs:
       print(len(docs), docs.recovery)
       docs.checkpoint()
   ```

The report's `legacy_server_sidecars` entry counts imported records, ignored tail bytes and stale
entries removed. The legacy journal is retained. Subsequent opens use the document journal.
Opening an incomplete checkpoint reports the missing file. Restore the matching folder before retrying.
To roll back to the older server, restore the complete pre-upgrade backup. Running an older writer
against the upgraded folder can separate dense and sparse state again.

`rejected_legacy_metadata_adds` counts an older failure where metadata validation rejected an add
and its proposed vectors are absent. Recovery preserves the prior live version and reports the count
until checkpoint. Conflicting vector evidence raises a recovery error. A 1.2.1 request that actually
wrote a dense row while omitting a sidecar needs application data to reconstruct the missing embedding.

## Operating a local collection

1. Keep the encoder model snapshot, its prefix convention and original source documents alongside
   the application. Record the model with the collection: `Collection.open(folder, embedding={"model": ...,
   "revision": ..., "normalize": True, "query_prefix": ...})` (REST: `"embedding"` when creating). A later open
   with a different fingerprint raises; vectors from another model cannot be detected by their dimension.
2. Publish updates with `upsert`; inspect tombstones, capacity, live metadata and text storage. Give each
   import batch a `batch_id` (REST: `batch_id` or an `Idempotency-Key` header): after a lost response, resend
   it unchanged, and it is applied once. A durable collection remembers its last 65,536 batch ids.
3. Run compaction with `--shrink-capacity` when reclaiming historical capacity is worth a rebuild.
   It needs old and new structures in memory simultaneously; reserved headroom may be useful for
   write-heavy applications. No automatic graph threshold has been fitted to the toy probes.
4. Preview snapshot cleanup, then apply it. Capacity reclamation and disk retention are separate. Preview
   maintenance the same way: `collection.maintain(dry_run=True)` lists the passes and their sizes; the
   structural ones (compaction, link refinement) take the graph's exclusive lock while they run.
   `epzero.estimate_memory(n, dim, ...)` gives the steady-state and compaction-peak bytes to plan headroom.
5. Back up the committed manifest and its referenced generation together while coordinating with
   cleanup. Retain the installed package version and encoder configuration with the backup.

Local process-exit tests do not certify power-loss durability or a network filesystem. Do not
delete `.collection.lock` while any process uses the folder. Older readers must upgrade for v2
metadata and do not participate in the new locking protocol.

## Historical validation of the December 2 snapshot release candidate

Linux source-built wheels, native tests, mixed workload observations, compatibility fixtures and
recovery tests are recorded with hashes in the independent-work checkpoint. A local Linux wheel
is not a manylinux certification. The Windows candidate was built with MSVC 14.44 and a workspace-local
Microsoft Windows SDK 10.0.26100.3916, then passed 167 collection tests (two platform skips),
82 research tests and a 24-cycle recovery probe with eight deliberate process exits. Linux passed
169 collection tests, 82 research tests and 128 native tests. These are CPython 3.11 Windows and
CPython 3.12 Linux checks, not validation of every supported platform. Use platform wheel CI before publishing.
No release, remote service or package registry upload is performed by this work.
The Python package is identified as `0.7.0.dev0` so the candidate cannot be mistaken for the
released `0.6.0` package. Older experiment records retain the versions actually used in those runs.

The subsequent [source-release check](release-validation-20261202.md) rebuilt the corrected source
archive in isolation and passed all 260 packaged Python tests on Linux, with LangChain, LlamaIndex,
Haystack and the TREC metric reference installed. Source/wheel artifacts now include the repository
license. The release workflow adds source-archive testing before publication; the remaining
platform matrix still needs a real CI run.

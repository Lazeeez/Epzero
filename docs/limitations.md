# Known limitations and trade-offs

The document and maintenance fixes below are included in OSS 1.3.0. The performance
figures are historical. The [scoreboard](scoreboard.md) and [performance log](performance.md)
identify the workload and settings for each comparison.

## Document writes and upgrades

| Consumer operation | 1.2.1 caveat | 1.3.0 behavior |
| --- | --- | --- |
| Replace a document with invalid metadata | A rejected add can leave a document journal record that prevents reopening. | The document journal commits after all supplied indexes accept the batch. A rejected replacement preserves the previous document. |
| Patch several documents | A later invalid field can leave earlier rows changed in memory. | Collection rolls back staged rows on rejection. A successful durable batch uses one document record. |
| Upsert through REST | A rejected modality can leave a dense document, and an old sparse or MaxSim label can consume a top result after replacement. | REST sends the whole request through Collection. Replacement retires all old modalities. An omitted optional sparse or token vector leaves the new document without that modality. |
| Run growth maintenance repeatedly | A calibrated graph can refine the same tail on every call. | The open graph tracks processed slots and waits for the next growth threshold. The report includes the number of refined nodes. New snapshots preserve this cursor. |

For a 1.2.1 REST folder, keep a closed backup before the first upgrade. Opening the folder imports the
legacy sidecar journal and publishes updated snapshots. A dense document already acknowledged or
partially written by the old server stays present. An embedding missing from that folder needs its source
data to rebuild. Recovery details and the rollback procedure are in the [deployment guide](collection-deployment.md).

See [deployment](collection-deployment.md) for the optional tail limit and compaction preflight.
Maintenance still takes an exclusive graph lock for structural work. It has no elapsed-time or peak-memory
budget. In a seeded 200-to-400-vector check, the first growth pass visited 394 nodes, including older
neighbors, and an immediate second pass visited zero. This count measures work on that graph.
Recall still needs an independent sample of representative queries.
When RecallGuard changes its search beam, it starts a fresh sampling window. A report with
`samples == 0` means that the current window has no measurement yet, even after `drain()` completes.

## Speed

- **Text embeddings at recall 0.90-0.95.** Glass's 4-bit walk is faster there: Epzero 0.64-0.96x on most VIBE text
  sets (DBpedia and, at 0.95, Simple Wikipedia excepted), 0.63-0.68x on GooAQ at every recall, and 0.51-0.87x at 100
  neighbours on most text sets at 0.95 (round 14, Xeon Gold 6226). Epzero leads at 0.98-0.99, on the classic
  benchmarks and on text-to-image search. *Trade-off:* Epzero's default walk uses 8-bit codes on principal directions,
  which reaches high recall cheaply but spends more per step than a 4-bit walk at moderate recall. 4-bit codes
  (`code_bits=4`, or `measure_code_bits=True` to time both) help full-dimension walks: on GooAQ they bring Epzero
  from 0.65x of Glass's 4-bit walk to 0.92x, on Yahoo from 0.89x to 1.12x (round 17, k = 10, recall 0.95). Since
  1.3.0, when the planner walks every dimension (dim >= 256, recall <= 0.96) `build()` times both widths on the one
  graph and keeps 4 bits only where they are at least 3% faster; 1.2.x fixed 4 bits there without measuring. On
  direction walks 4-bit codes lose ranking accuracy; since 1.1.0 `code_bits=4` rotates the directions, which
  made 4-bit walks 1.03-1.17x faster on the four datasets measured and lets GIST reach 0.97, but there they are still a
  per-dataset choice against the 8-bit default (0.95-1.08x on AG News, arXiv and DBpedia, 0.36x on GIST).
  `measure_code_bits` times rotated 4-bit walks against unrotated 8-bit walks whenever principal directions are used.
  `epzero.build(..., preset="fast")` skips `refine`/`fill_after` and selects 4-bit SQ8 codes on `dim >= 256` at
  moderate recall (`<= 0.96`) for 2-3x faster builds (override with `code_bits=8`); `preset="high_recall"` (or `M=0`
  adaptive `M`) widens graph connectivity (`M=24..32`, `ef_construction>=240..300`) for high-recall flat/isotropic
  workloads; and `Quantization::RaBitQ` with `code_bits=4` supports zero-rerank compressed-only indexes
  (`keep_vectors=False`, ~7.5x RAM reduction).
- **Most published server numbers predate 1.1.** Rounds 16 and 17 measured 1.0.1 on a Xeon Gold 6226 (the same
  default walk as 1.1.0; 1-17% faster than 0.6.0 in round 15). The other server results, on Gold 6226, EPYC 7513
  and Threadripper, were taken on 0.3-0.6 and are being rerun on 1.2.1.
- **Per-dataset tuning in the classic comparisons.** The GIST1M, DBpedia, DEEP10M and GloVe-100 headline results use
  each dataset's best settings, chosen on the queries they are measured on; `epzero.build` with no settings is
  reported separately (it matched hand-tuned settings within 1-5% in round 7).
- **Builds.** 0.4-0.8x the time of Glass's full-precision build, but 1.1-2.2x the time of Glass's 4-bit build,
  and 2.5-5.5x on text-to-image sets where `build` also checks the walk on your queries (round 16, Xeon Gold 6226,
  12 datasets at k = 10 and 100). The refine pass, fill-after and calibration cost the difference; use
  `preset="fast"` (or turn off `refine=False`, `fill_after=False`, or fix `ef`) for 2-3x faster builds at a small
  recall/QPS trade-off.

## Recall and quality

- **Calibration is an estimate.** `epzero.build` calibrates the beam width on held-out rows or on your queries.
  That estimates average recall on similar queries; it is not a per-query guarantee and says nothing about queries
  unlike the sample.
- **Growth recalibration needs batches.** Since 1.3.0, `Index.add` recalibrates the beam when a batch takes the
  index past twice its calibrated size, on rows of that batch held back until measured. A stream of batches under
  200 rows never triggers it: call `recalibrate(queries)` when `health()` advises it, or `auto_maintain(queries=...)`.
- **Averages hide who is missed.** In incrementally grown graphs the newest vectors can be found less often than the
  oldest, by about 1-3 points of miss rate in our measurements, while the average recall barely moves. Pass
  `preset="streaming"` (which enables `extra_backlinks=2`) or call `refine_links(first=...)` to mitigate arrival bias
  at extra insertion cost; the default `preset="balanced"` keeps standard insertions for static/bulk-built graphs.
- **GloVe-100 tops out below 0.98** with the graph sizes tried (0.955 in VIBE's runs, whose grid stops at M 32; about
  0.97 at 10 neighbours with M 16). For comparison, hnswlib reaches 0.986 there only at M 96; larger graphs for
  Epzero on GloVe are not yet measured.
- **Half-precision vectors** (`half_vectors=True`) halve the largest part of the index but cost 0.003-0.015 recall on
  some datasets and are therefore opt-in.

## Queries from a different distribution

- Walking on principal directions learned from the data can lose recall for queries from a different distribution (for
  example text searching image vectors: unadapted recall tops out below 0.90 on COCO). Two layers protect against this:
  - **Zero-sample online fallback (`auto_shift_fallback=True`, on by default):** at search time, Epzero checks each
    query's energy ratio inside the learned principal-direction subspace (reusing the query projection with negligible
    overhead); orthogonal / severely shifted queries automatically fall back to exact full-dimension traversal for that
    query when full vectors are in RAM (`SearchStats::shift_fallback`).
  - **Build-time calibration:** for best speed on a known shifted workload, pass sample queries to `epzero.build`
    (`queries=...`) and set `check_walk=True` so the beam width and walk mode are calibrated directly on them.
- **Without sample queries, cross-modal recall is far below target.** On LAION (300,000 image vectors, k = 10, target
  0.95) every build calibrated on image rows reached 0.71-0.78 on text queries, and 4-bit walks lost another 7 points
  against 8-bit. With 1,000 sample text queries passed as `queries=`, the default kept 8 bits and reached 0.939 on
  held-out text queries. The shift fallback above does not catch this: text queries still lie in the images' subspace.

## Persistence and concurrency

- **Two persistence modes for Collections.** `Collection.build()` / `save()` / `load()` use atomic generation
  snapshots without a per-document WAL; pass `save(folder, if_unmodified=True)` for optimistic conflict detection
  so independent readers cannot silently overwrite each other. For crash-safe incremental durability, use
  `epzero.Collection.open(folder, dim=..., text=...)` (or migrate any snapshot with `Collection.to_durable(folder)`),
  which pairs `epzero.Database` (CRC32C WAL + auto-grow + online compaction + filtered search + `health()` /
  `refine_links()` / `set_extra_backlinks()`) with an exclusively locked, auto-checkpointing CRC32-framed
  `docs.wal`. A durable checkpoint writes several index files and advances the document sequence after those writes.
- **RAM-resident working set.** Epzero OSS loads the entire index into RAM (`Database` and `Collection` do not
  page vectors off disk with mmap). Compaction and snapshot migration temporarily need memory for both the old
  and new graphs.
- **Durability boundaries.** Atomic generation saves and WAL fsyncs survive process crashes and torn WAL tails;
  unbuffered power loss on consumer drives and network filesystems (NFS/SMB) are not certified.
- **Python and REST concurrency.** Operations on one Collection serialize under its lock. A batch query can use
  native threads. Service latency under concurrent search, updates and maintenance needs a service-level measurement.
  Consumers that access raw index objects directly take responsibility for coordinating those operations.
- **Native index concurrency.** Concurrent searches share a reader lock and a persistent
  thread pool. `Index.add()` takes only the shared lock on the fast path (allowing concurrent readers and concurrent
  writers to scale in parallel on HNSW's per-node locks), acquiring the exclusive lock only when capacity must grow
  (`reserve()`). Under `SyncMode::Always`, concurrent `Database::upsert()`/`remove()` callers automatically coalesce
  into a single leader/follower WAL group-commit `fsync` (`group_commit=true`, up to `group_commit_max_batch=64`
  writers per flush). Structural maintenance (`compact`, `retrain_nav`, `refine_links`) still serializes mutations;
  `Database::compact()` rebuilds the compacted graph off the read lock and swaps atomically.
- Snapshot and sidecar parsers (`HnswIndex`, `TextIndex`, `SparseIndex`, `MultiVectorIndex`, `BinaryIndex`) enforce
  strict `file_bytes` bounds before allocating buffers to reject truncated or OOM-bomb files, though loading untrusted
  files from hostile sources is still not a formal security sandbox.

## Filtering and metadata

- `epzero.Metadata` and `Collection` support exact/range predicates, `$in`/`$nin`, `$exists` (`True`/`False`),
  `$prefix`/`$contains` with `$icase`, array fields (`list[str]` / `list[int]`) with `$contains_any`/`$contains_all`,
  geo coordinates (`{"lat": ..., "lon": ...}`) with latitude-band indexed `$geo_radius` (exact Haversine), compound
  `$and`/`$or`/`$not` boolean trees, in-place `patch()` / `update_metadata()` / atomic batch `update_metadata_many()`,
  and `count()`/`facets()`/`stats()` aggregations. String `$prefix` queries use sorted per-field string indexes
  (`O(log U + K)`); opt-in 3-gram inverted indexing (`Metadata.enable_trigram_index(field)`) accelerates `$contains`
  sublinearly without bloating memory on fields that do not need it. For categorical filters in the 0.5–10% selectivity
  valley, `Index.build_payload_links(groups)` adds Qdrant-style intra-group shortcut edges.

## Scope and platforms

- Supported wheels: CPython 3.10-3.13 on Linux x86-64 and ARM64 (manylinux_2_28), macOS 13.3+ (Intel and Apple
  Silicon) and Windows x86-64. x86-64 dispatches AVX2 / AVX-VNNI / AVX-512 / AVX-512 VNNI 4-way batched kernels
  at runtime; ARM64 runs baseline NEON and dispatches ARMv8.2 SDOT (`vdotq_s32`) integer SQ8/SQ4 kernels at
  runtime (`getauxval` / `sysctlbyname`) on CPUs that support them (Graviton 2/3/4, Ampere Altra, Apple Silicon).
  Other platforms need a source build and are untested.
- **Multi-modal, full-text & GPU support:** Epzero 1.2.1 integrates `SparseIndex` (Block-Max WAND with automatic
  dead-majority compaction for SPLADE/BGE-M3/BM42), `MultiVectorIndex` (ColBERT/ColPali MaxSim in FP32 or 4x SQ8
  with sublinear HNSW centroid stage-1 pruning and `compact()`), `BinaryIndex` (32x bit-packed Hamming HNSW with
  hardware POPCNT, parallel batch ingestion/search, filtered float search, and `compact()`), and `TextIndex` (BM25 with
  UTF-8 Unicode case-folding, CJK overlapping bigrams, exact `"phrase"` matching, `prefix*` wildcards, and bounded
  Damerau-Levenshtein fuzzy `term~` / `max_edits`) directly into standalone `Collection` (both snapshot and durable
  `docs.wal` modes, including hybrid RRF and ColBERT stage-2 reranking). Also includes direct `Index.add_int8()`, a
  hardened zero-dependency HTTP/REST server (`epzero-serve` / `EpzeroServer` with OpenAPI 3.0, Bearer auth, native TLS,
  Prometheus `/metrics` and request body/timeout limits), and an optional native
  CUDA C++ GPU backend (`EPZERO_BUILD_CUDA=AUTO|ON|OFF`: `GpuIndex` FP32/FP16 Tensor-Core GEMM with
  `remove`/`upsert`/`compact`/`filter`, `MultiGpuIndex` multi-device sharded exact search with parallel fan-out,
  `GpuHnswIndex` warp-cooperative graph traversal with optional 4x VRAM-compressed GPU-resident SQ8 (`use_sq8=True`)
  and optional on-GPU FP16/FP32 exact top-K rerank (`rerank_on_gpu=True`), live incremental `add_batch()`, VRAM
  `compact()`, `filter`, `remove`, and `ef` up to 1024, `MultiGpuHnswIndex` multi-device sharded HNSW with parallel
  fan-out, plus GPU PCA/exact-kNN offload). GPU acceleration requires an NVIDIA CUDA GPU and CUDA Toolkit (`nvcc` +
  `cuBLAS`); CPU-only builds compile cleanly without CUDA.
- The distributed cluster (`epzero-node` / `epzero-router`) and browser demo are experimental and outside the
  1.2 support contract. `epzero-node` supports `--quantization none|sq8|rabitq`, `--nav-dim`, `--code-bits`,
  `--half-vectors`, `--multivector-dim`, `--min-in-sync-replicas`, `--auth-token`, `--tls-cert`/`--tls-key`/`--tls-ca`,
  auto-grow shards (`--no-auto-grow` to opt out), and online maintenance & replicated multi-modal gRPC RPCs (`Health`,
  `Compact`, `RetrainNav`, `RefineLinks`, `UpsertSparse`/`SearchSparse`, `UpsertMultiVector`/`SearchMultiVector`,
  `UpsertBinary`/`SearchBinary`, `ReplicateSidecar`). `epzero-router` wires those RPCs to `/v1/admin/*` and
  `/v1/{sparse,multivector,binary}/*` HTTP endpoints, supports `-node-tls-ca` and `-node-auth-token-file` for
  end-to-end TLS + Bearer-authenticated node gRPC, and provides shard epoch fencing, quorum/ISR fencing (`-min-isr`,
  `-strict-failover`, `WriteConcernQuorum`), primary-to-replica failover, hedged reads, strong linearizable
  consistency, and optional `etcd` multi-router leader election; full Raft-replicated shard consensus is not
  implemented.
- Embedding models, chunking and relevance quality are the application's responsibility; `epzero.ir` evaluates
  retrieval but does not choose a model.

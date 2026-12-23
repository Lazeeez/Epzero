# Known limitations and trade-offs

[Documentation](README.md) · [Support matrix](python-1.0-contract.md#tested-distribution-matrix) · [Deployment](collection-deployment.md)

These notes cover OSS 1.4.0. See the [Xeon Gold 6226 comparison](server-cpu-20261213.md) and the [CPU pilot](fashion-cpu-20261212.md) for measured operating points.

## Document writes and upgrades

| Consumer operation | 1.2.1 caveat | 1.4.0 behavior |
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

## Search quality and resource use

- **Workload matters.** The pilot uses Euclidean distance and one CPU. Index size, memory bandwidth, filtering and thread count can change the ordering. The measured batch throughput cannot predict concurrent service latency.
- **Recall targets are estimates.** Calibrate on representative data and evaluate on a disjoint sample. Report the achieved recall, including settings that miss the target. Recheck after embedding or workload changes.
- **Monitor new items separately.** Track recall by insertion cohort alongside global recall, and inspect `in_degree_stats()` (`tail_ratio`, `low_frac`) as a zero-query arrival-starvation signal. Try `repair_tail()`, `extra_backlinks`, or targeted `refine_links` on a copy and measure update cost. Growth recalibration needs sufficiently large batches. For small writes check `health()` and schedule recalibration.
- **Compression changes the trade.** A smaller code can save memory yet require more graph visits. Reranking can improve ordering among visited candidates. Quantify recall loss before dropping the original vectors.
- **Distribution shift.** Evaluate uncommon, filtered and cross-modal queries separately. Test a full-vector baseline and monitor the rate of automatic fallback. Reassess after compaction or an embedding-model change.
- **Cross-modal search needs sample queries at build time.** The planner calibrates on rows of the data unless you pass `queries=`. When text queries searched image vectors, an index calibrated on the data for a 0.95 target reached only 0.74 to 0.80. Pass a sample of real queries to `epzero.build(..., queries=...)`, or call `index.check_queries(queries)` and then `index.recalibrate(queries)`, which restored 0.945 to 0.958 on the VIBE text-to-image sets. On COCO the default reduced-dimension walk could not reach 0.95 at any beam width; add `check_walk=True` there.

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
- **Native index concurrency.** Search is concurrent but not lock-free. Concurrent searches share a reader lock and a persistent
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
- **Multi-modal, full-text & GPU support:** Epzero integrates `SparseIndex` (Block-Max WAND with automatic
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
  [support contract](python-1.0-contract.md). By default the router refuses writes to a shard while one of its two
  copies is down. With `-min-isr 0` it accepts them on one copy, with `replicated: false`, and they are lost if that
  node dies before the replica catches up. See [read consistency](consistency.md). `epzero-node` supports `--quantization none|sq8|rabitq`, `--nav-dim`, `--code-bits`,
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

# Changelog

## 1.6.0, 2 January 2027

- Fixed automatic IDs on dense inserts and durable upserts. Earlier database builds could overwrite a live row after sparse explicit IDs, compaction or concurrent appends. Check existing data against its source and restore lost rows before continuing.
- Added ShardedIndex and epzero-shards for budgeted builds, calibrated search, verification, online repartitioning of immutable snapshots and verified rollback.
- Collection retrievals can run concurrently. Mutations wait for readers. Routers can limit shard fanout and require complete responses.

## 1.5.1, 2 January 2027

- Binary inserts without explicit labels now allocate unused IDs under the writer lock. Earlier versions could replace a live vector after deletion. Check affected indexes against the original data and restore any missing rows from a trusted copy.
- Packed and float binary searches resolve an allowed-label list once per batch. Deleted and subsequently replaced slots stay excluded from the selection.

## 1.5.0, 2 January 2027

- Short access lists avoid a full-index bitmap. Recompile filters from labels after a rebuild or reload. Using a filter from another graph now raises an error.
- Binary retrieval now scores small allowlists directly, fills short pages when enough labels match and reports buffered snapshot write errors. Batch storage grows geometrically.

- SQLite now supports committed dense and hybrid search with a persistent queue. Run `install(conn)` on upgrade to migrate existing triggers. Repeated UPSERTs on a pending ID now coalesce.
- Added the C# binding, Rust batch upsert and relocatable native bundles.
- Fixed recovery of durable batches and replica assignments. The browser demo can retry stalled downloads and recover from damaged cached models.

## 1.4.1

- Added the C11 ABI with batch upsert, Go and Rust bindings, Docker cluster support, a sidecar journal and monitoring examples.

- **The cluster no longer accepts writes that only one copy has.** `epzero-router -min-isr` now defaults to 1: while a shard's replica is down or catching up, writes to that shard get HTTP 503 instead of `replicated: false`. Start the router with `-min-isr 0`, or send `"write_concern": "primary"`, to keep the old behaviour. The Go library's `Config.MinInSyncReplicas` is still 0 unless set.
- **A warning when your queries look unlike your data.** An index from `epzero.build()` without `queries=` is calibrated on its own rows, which overstates recall for text queries against image vectors, for example. After the first 64 queries, `Index.search()` compares them with the data once and raises a `UserWarning` if they sit more than 1.5 times farther from their nearest neighbours.

## 1.4.0, 15 December 2026

- **Zero-query arrival-starvation health diagnostics (`in_degree_stats()` & `health()`).** Inspect layer-0 in-degree distribution in a single $O(N M_0)$ pass (`mean`, `min`, `max`, `zero_count`, `low_count`, `low_frac`, `head_mean`, `tail_mean`, `tail_ratio`) on `Index`, `Database`, and `Collection`. `health()` now reports `low_indeg_frac` and `tail_indeg_ratio`, and surfaces `repair_tail()` advice when large incrementally grown graphs exhibit tail starvation.
- **Zero-memory degree-aware bounded tail repair (`repair_tail()`).** Adds targeted reverse layer-0 links to arrival-starved nodes within the existing `2 * M` slot cap (zero extra RAM) across three scopes (`recent_indeg`, `recent_tail`, `global_indeg`), while enforcing a strict in-degree floor guard (`min_safe_indeg`, default `4`) so well-connected low-degree neighbors are never evicted. Available on `Index`, `Database` (with durable checkpointing), and `Collection`.
- **Closed-loop maintenance & REST server support.** `auto_maintain(..., repair_mode="degree_aware")` runs bounded degree-aware repair on grown or starved tails (default `repair_mode="refine"` unchanged). `epzero-serve` adds `POST /collections/{name}/repair` (with OpenAPI `Repair` schema) and exports Prometheus gauges `epzero_collection_low_indeg_frac` and `epzero_collection_tail_indeg_ratio` on `/metrics`.

No index rebuild or snapshot migration is required when upgrading from 1.3.x. Saved snapshot and WAL formats are unchanged.

## 1.3.1, 13 December 2026

- Check your installation with `epzero-collection --version` or `epzero-serve --version`. Both print the edition and package version.
- Run `epzero-collection validate documents.jsonl` before importing. Add `--dimensions 384` to check an encoder's expected width. Validation reads one row at a time and keeps an ID lookup for duplicate detection.
- Import errors identify the input line. The CLI accepts UTF-8 files with a byte order mark and reports conflicting IDs, invalid JSON, mixed text fields and invalid float32 vectors.
- Pipe a single JSON array into `query --vector -` to avoid copying long embeddings.
- The installation guide, notebook setup and command examples now cover this patch.

No index rebuild or snapshot migration is required when upgrading from 1.3.0. Search algorithms and saved formats are unchanged. The published benchmark tables still describe OSS 1.3.0 and Pro 1.4.0.

## 1.3.0, 12 December 2026

Existing 1.2.x collections remain readable. Back up the complete folder before upgrading.

- Snapshots keep the growth cursor across restarts. Use `max_refine_nodes` to split a pass
  and `max_compaction_bytes` to defer a plan that needs a second large graph.
- Retry IDs survive CLI snapshot updates and interrupted durable checkpoints. The loader
  verifies the active retry ledger and checks for missing declared snapshot components.
- REST rejects conflicting retry keys. The CLI accepts `upsert --batch-id`.
- **Growing indexes keep their recall target.** A beam calibrated at one size misses more as the graph grows:
  CC-News (k = 10, target 0.95) built at 2,000 rows and grown to 262,000 by insertion reached 0.853 on real
  queries with its old ef 18. `Index.add` now recalibrates when a batch takes an automatically calibrated index
  past twice its calibrated size, on a few hundred of the batch's rows held back until the beam is measured
  (the rows build() calibrates on are likewise not in the graph): the same stream reached 0.957 (ef 48).
  Batches under 200 rows don't trigger it; `recalibrate(queries)` and `health()` advice remain for those.
  `add(..., recalibrate=False)` opts out. A fixed ef is never changed.
- **Recalibrating no longer cancels growth refinement.** `auto_maintain`'s arrival-bias pass measured the new
  tail from the calibrated size, so a recalibration after growth (automatic, or `recalibrate()` by hand in
  1.2.x) marked the unrefined tail as refined. The tail now starts at the size the graph was built with.
- **No 8-bit codes fitted on a handful of rows.** Code ranges fitted on very few rows clamp everything added
  later: an index built from one vector and grown to 2,000 found a vector's own nearest neighbour 28% of the
  time (dim 8). Below 1,000 rows `build()` keeps full-precision vectors (the plan says why).
- **4-bit walks on every dimension are measured, not assumed.** 1.2.0 fixed 4 bits whenever the planner walks
  every dimension (dim >= 256, recall <= 0.96). Both widths are now calibrated and timed on the one graph and 4
  bits are kept only if 3% faster. On LAION (300,000 image vectors, text queries passed as `queries=`) this
  keeps 8 bits (181 against 224 us) and reaches 0.939 on held-out text queries. Without representative queries
  every width calibrates on image rows and misses the target on text queries (0.71-0.78): pass `queries=` for
  cross-modal search. `preset="fast"` still fixes 4 bits.
- **Retry-safe imports.** `Collection.add(..., batch_id=...)` applies a batch once: a retry with the same
  contents returns False, reuse for different contents raises. Durable collections keep the last 65,536 ids
  across checkpoints and reopens. REST upserts take `batch_id` or an `Idempotency-Key` header and report
  `applied`.
- **Embedding fingerprints.** `Collection.open(..., embedding={...})` and `Collection.build(..., embedding=...)`
  record the model and conventions that produced the vectors; reopening with a different fingerprint raises
  (equal dimensions cannot tell two encoders apart). REST `create` accepts and reports it.
- **REST contract.** Responses carry `X-Request-ID` (echoed or generated) and errors a machine-readable `code`;
  `max_inflight` (default 64, `--max-inflight`) answers 503 with `Retry-After` beyond it, health and metrics
  always served; the OpenAPI document has request and response schemas; a response sent with the request body
  unread (413, 503) closes the connection instead of leaving the body to be parsed as the next request.
  `/metrics` times every response from its request's start (searches recorded 0 s before) and adds a latency
  histogram per route.
- **Maintenance dry runs and memory estimates.** `auto_maintain(..., dry_run=True)` lists the passes it would
  run with their sizes and changes nothing. `epzero.estimate_memory(n, dim, ...)` gives an index's steady-state,
  build-peak, compaction-peak and GPU bytes from the engine's own record layout (within 5% of filled indexes in
  five layouts).
- **RecallGuard samples per query.** Sampling every n-th query aliased with periodic traffic (with every 10th
  query of one kind, 10% sampling saw only that kind); queries are now sampled by a hash of their arrival
  number, and `RecallGuard.coverage()` reports observed, checked and dropped queries.
- **Fixes.** Snapshot pruning and inventory rejected collections with sparse, multi-vector or binary data;
  `Collection.build` can now give multi-vectors their own metric (`multivector_metric`), so an L2 collection can
  hold them; a results page no longer comes back short when a label has no live document.

## 1.2.2 (2026-12-11)

- Python and REST now commit a document batch through the same Collection journal. Rejected replacement
  and metadata batches preserve earlier rows. Sparse and MaxSim replacements retire the previous label.
- Opening a 1.2.1 REST folder imports its legacy modality snapshots and journal. Recovery reports retired
  entries and recognized rolled-back metadata writes. Back up the closed folder before upgrading.
- Document journal appends handle short writes and sync errors. An uncertain rollback requires a reopen.
  Reopening reconciles uncommitted vector labels across gaps left by failed reservations.
- Opening a checkpoint reports missing component files before reconciling vectors. Closing a durable
  Collection releases its native vector journal so the closed folder can be moved or removed on Windows.
- Growth maintenance remembers the processed tail for the lifetime of the open graph and reports
  `refined_nodes`. Collection maintenance compacts its modality indexes and checkpoints durable collections.

## 1.2.1 (2026-12-08)

Hardening, self-healing upkeep, GPU exact rerank, cluster TLS/quorum/sidecar replication, and benchmark-freeze release:

- **CUDA GPU SQ8 + on-GPU FP16/FP32 exact rerank & Multi-GPU HNSW:** `GpuHnswIndex(use_sq8=True, rerank_on_gpu=True)`
  performs in-kernel 4-warp exact FP16/FP32 rerank directly on the GPU over top candidates (`rerank=0` auto-sizes
  `min(max(4*k, 32), ef)`), recovering full recall at 4× smaller GPU traversal footprint; `MultiGpuHnswIndex` shards large
  HNSW graphs across multiple CUDA devices with parallel per-GPU search and merge.
- **Self-healing maintenance, presets & online shift telemetry:** Added `BuildPreset` (`preset="fast" | "streaming" |
  "high_recall"`), online `auto_shift_fallback` (enabled by default in `Index.search()`) with `Index.search_stats()` and
  `trace()["shift_fallback"]` telemetry, and zero-knob `epzero.auto_maintain()` / `Collection.maintain()` closing the
  `health()` → compact / retrain_nav / requantize / refine_links / recalibrate loop in place.
- **`TextIndex` v2 & multi-modal durable `Collection.open()`:** Upgraded `TextIndex` with Unicode diacritic folding, CJK
  bigrams, phrase search (`"exact phrase"`), prefix (`tok*`), and fuzzy Levenshtein matching (`~1`/`~2`); extended
  `Collection.open()` to persist and recover Sparse, MultiVector, and Binary sidecars alongside Dense + BM25 + Metadata.
- **WAL group commit & lock-free concurrency hardening:** Added real concurrent-writer WAL `GroupCommit` (`SyncMode::Batch`)
  amortizing `fdatasync`/`FlushFileBuffers` across threads, and switched `HnswIndex::add()` neighbor wiring to bottom-up
  (`layer = 0` first) so lock-free readers descending upper layers never observe a freshly inserted node before its layer-0
  links are published.
- **Cluster TLS, Bearer auth, quorum/ISR & replicated sidecars:** Wired `-node-tls-ca`, `-node-tls-server-name`, and
  `-node-auth-token-file` into `epzero-router` (plus `--tls-ca`, `--tls-server-name`, and peer auth forwarding on
  `epzero-node`), added configurable quorum/ISR fencing (`-min-isr`, `-strict-failover`, `--min-in-sync-replicas`), and
  replicated `SparseIndex`, `MultiVectorIndex`, and `BinaryIndex` across shard replicas (`ReplicateSidecar`, `UpsertBinary`,
  `SearchBinary`, and snapshot transfer in `Fetch`).
- Verified the C++20, Go cluster, Python and adapter suites, including a two-node TLS deployment.

## 1.2.0 (2026-12-07)

Major engineering and feature release (backward-compatible snapshot & metadata binary formats):

- **4-way batched SIMD kernels & hot-path speedups:** 4-way batched SQ8/SQ4/FP32/FP16 kernels across AVX-512,
  AVX-512 VNNI (with pre-permuted 4-bit weights), AVX-VNNI, AVX2, F16C, and NEON; runtime-dispatched ARMv8.2
  NEON dotprod (`vdotq_s32`) SQ8/SQ4 kernels (`getauxval` / `sysctlbyname`); persistent C++20 `ParallelPool`
  with guided chunk stealing; hybrid L1-resident hash `VisitedList` for >2M indexes; zero-allocation
  `HnswIndex::search_into()` / `Database::search_batch_into()`; 4-way batched `fill_free_links()`.
- **Crash-safe WAL-backed `epzero.Collection.open()`:** Pairs C++ `Database` (`auto_grow=True` by default)
  with an exclusively locked, auto-checkpointing CRC32-framed `docs.wal`, atomic `checkpoint()`, torn-WAL
  recovery, bidirectional crash reconciliation, `update_metadata_many()`, `get_vector()`, `health()`,
  `refine_links()`, `set_extra_backlinks()`, and lossless `Collection.to_durable()`.
- **Rich `Metadata` engine & snapshot safety:** Added `$and`/`$or`/`$not` boolean trees, `O(log U + K)`
  sorted `$prefix` and lazy thread-safe `$icase` indexing, `$contains`, `$exists: False`, partial `patch()`,
  `count()`, `facets()`, numeric `stats()`, `Collection.retrieve(where=..., offset=...)` pagination, and
  optimistic snapshot conflict checks (`Collection.save(..., if_unmodified=True)`).
- **Database & cluster upgrades:** Added `Database` filtered search (`search_filtered`, `search_batch_into`),
  online compaction (`Database.compact()` off the read lock), `health()`, `refine_links()`, `set_extra_backlinks()`,
  `get_vector()`, and default shard auto-grow in `epzero-node` (`--no-auto-grow` to opt out), plus `--quantization`,
  `--nav-dim`, `--code-bits`, `--half-vectors`, `--no-keep-vectors`, Bearer `--auth-token`, and `--tls-cert`/`--tls-key`.
- **Native CUDA C++ GPU backend (`EPZERO_BUILD_CUDA=AUTO|ON|OFF`):** `GpuIndex` (VRAM-resident FP32/FP16 Tensor-Core
  cuBLAS GEMM + fused warp Top-K + optional filter mask), `GpuHnswIndex` (`Index.to_gpu()`, CAGRA-style warp-cooperative
  GPU HNSW graph search), and automatic cuBLAS offload in `pca::covariance()` and `build_auto()` exact ground truth.
- **Native modern vector modalities:** `SparseIndex` (Block-Max WAND for SPLADE/BGE-M3/BM42), `MultiVectorIndex`
  (ColBERT/ColPali MaxSim in FP32 and 4x SQ8 with 2-stage centroid pre-filter & filtered rerank), `BinaryIndex`
  (32x bit-packed Hamming HNSW with hardware POPCNT), and direct `Index.add_int8()`.
- **Metadata v2, payload-aware graph links, 4-bit Extended RaBitQ & REST server:** Added array metadata
  (`$contains_any`, `$contains_all`), `GeoPoint` (`$geo_radius` with latitude-band pruning + exact Haversine),
  opt-in 3-gram inverted index (`Metadata.enable_trigram_index()`), Qdrant-style `Index.build_payload_links()`,
  zero-rerank 4-bit Extended RaBitQ (`Quantization::RaBitQ` + `code_bits=4` + `keep_vectors=False`, ~7.5x compression),
  smart auto-4bit on flat high-dim spaces (`dim >= 256`, `recall <= 0.96`), and zero-dependency `epzero-serve` /
  `EpzeroServer` HTTP/REST server with OpenAPI 3.0 and Bearer auth.

## 1.1.0 (2026-12-06)

Minor release: rotated principal directions for 4-bit walks. The default 8-bit walk, the file format and every
existing calling convention are unchanged; indexes built by 1.1.0 load in 1.0.x.

- **`nav_rotate`, on by default for 4-bit walks.** `epzero.build(..., code_bits=4)` on data where the planner picks
  principal directions now rotates them (the plan note says why); `nav_rotate=False` restores the 1.0.1 behaviour,
  `nav_rotate=True` asks for it with any width. It stays off for the 8-bit default and for `measure_code_bits=True`,
  whose width is chosen after the build (rotating for that choice was not measured). `HnswParams::nav_rotate` and
  `epzero.Index(nav_rotate=...)` stay off unless set.
  - Round 17 (Xeon Gold 6226, datasets of 0.68M-1.5M vectors, Glass-SQ4 control). The planner walked on directions
    on 4 of its 7 datasets; on GooAQ, Yahoo and ImageNet-CLIP it chose none, so rotation did nothing and their two
    arms were identical builds (they differed by up to 7%, which is the noise within a run). On the 4 that apply, at
    recall 0.95, rotated 4-bit walks were faster than plain ones at k = 10 and 100: arXiv 1.15x and 1.17x, AG News
    1.07x and 1.06x, DBpedia 1.03x and 1.05x (within noise); on GIST they reach recall 0.97 where plain 4-bit codes
    stop at 0.93 (k = 100: 0.94 against 0.93). They reach 0.98 wherever plain ones do, never ran slower, and build in
    the same time (GIST 0.88x).
  - Evidence, honestly stated: the prediction recorded before the run asked for a gain on at least 5 of 7 datasets,
    which only 4 testable datasets cannot meet. The default rests on every applicable dataset gaining with none
    losing, the error reduction the theory predicts (matched offline on AG News, arXiv, COCO and GIST), and the
    pilot on a private system. It changes only builds that fix `code_bits=4` on directions.
  - Rotation does not help 8-bit walks (GIST 0.93x at 0.95, 0.81x at 0.98; the others 0.99-1.01x), so the default
    walk is untouched.
  - Choosing 4 bits yourself: on directions, rotated 4-bit walks against the 8-bit default at recall 0.95 (k = 10)
    were 1.08x on DBpedia, 1.01x on AG News, 0.95x on arXiv and 0.36x on GIST. Where the planner walks every dimension,
    plain 4-bit walks were 1.42x on GooAQ, 1.27x on Yahoo and 1.06x on ImageNet-CLIP; on GooAQ that is 0.92x of
    Glass's 4-bit walk instead of 0.65x. `measure_code_bits=True` times both widths per dataset; making it rotate is
    the next measurement.

## Earlier `nav_rotate` notes (branch, before round 17)

- **`nav_rotate` (opt-in):** `epzero.build(..., nav_rotate=True)` (C++: `HnswParams::nav_rotate`) expresses the
  principal directions in a random orthonormal basis of the same subspace, so every code has about the same variance.
  With per-dimension code ranges, a dot product's code error grows with sum_i E[q_i^2] range_i^2; equal variances
  minimize it (Cauchy-Schwarz). The rotation is folded into the stored directions: free at query time, no file-format
  change (the rotated directions are what is saved), older readers load the index.
  - Measured (private system, AVX2, 300k-vector samples, one thread, QPS interpolated at each recall): 4-bit walks on
    rotated directions are 1.06-1.43x faster than on plain ones (GIST 3.2x, and it then reaches recall 0.95-0.98,
    which plain 4-bit codes never do; arXiv reaches 0.99). The 4-bit error reduction matched the prediction on AG News,
    arXiv, COCO and GIST (e.g. GIST 24.1x predicted, 23.9x measured).
  - Trade-offs: rotated 4-bit walks were still 0.81-0.87x as fast as the default 8-bit walk on that CPU, and rotation
    slightly slows 8-bit walks (0.95-1.0x: their code error is already negligible, and spreading a query's weight
    weakens the exact float scoring of its largest coordinates). Full-dimension walks (no principal directions) are
    unchanged; rotating them would need a transform at query time. The flag itself is not saved, so a loaded index's
    `plan.nav_rotate` reads False although its directions are rotated (its build note is kept).
  - Status then: opt-in until round 17 measured it on Gold 6226; 1.1.0 above records the outcome.

## 1.0.1 (2026-12-04)

Performance and packaging patch release for the `1.0` series, and the pinned target for the upstream VIBE submission.

- **AVX-512 FP16 & VNNI SIMD optimizations:** Added 512-bit AVX-512 FP16 distance and conversion kernels (`l2_half_avx512`, `ip_half_avx512`, `half_to_float_avx512`, `float_to_half_avx512`), SIMD `float_to_half` dispatch across AVX-512, F16C and NEON, 4-way unrolled `sq8_dot_avx512`, and 4-accumulator `sq4_int_dot_avx512vnni` (256 codes per iteration).
- **SQ4 & build-path optimizations:** Block-vectorized `sq4::pack()` and `sq4::decode_affine()`, eliminated per-node heap allocations in `HnswIndex::add()`, `connect()`, `add_extra_backlinks()`, and `fill_free_links()`, 4-row dynamically blocked `pca::covariance()`, and hoisted BM25 loop invariants in `TextIndex`.
- **Packaging & benchmark readiness:** Pinned the upstream VIBE adapter (`vibe/epzero/image.def` and `public-benchmark.yml`) to `epzero==1.0.1`, enforced LF line endings via `.gitattributes`, and updated the source-tree `__version__` fallback.

## 1.0.0 (2026-12-03)

This release establishes the supported embedded Python library and local collection CLI.
See the Python 1.0 compatibility contract for API stability, persistence and operational limits.
The distributed cluster and browser demonstration remain experimental.

Collection persistence and local document workflows are the focus of this release candidate.
The native vector/text file formats remain compatible with 0.6.0; newly saved Collection metadata
uses version 2 and requires upgraded readers.

- Collection replacements stage new labels before retiring old documents. Live document metadata
  no longer allocates an entry for every historical label; retired labels are never reused.
- Collection saves publish complete vector/text/ID generations through an atomic manifest.
  Cooperating CLI writers coordinate the entire load/update/save operation with a folder lock.
  Explicit snapshot inventory and preview-first pruning control retained disk space.
- Collection compaction rebuilds live graph and keyword structures. `shrink_capacity=True` (CLI
  `--shrink-capacity`) also releases historical graph capacity; default compaction retains it.
  Text rebuilding discards obsolete vocabulary and postings while preserving keyword scores.
- `epzero-collection` provides build, upsert, remove, query, inspect, compact and prune commands.
  Optional local-model `embed` and `encode-query` commands prepare text vectors in batches.
  Embedding output refuses overwrite and is published only after complete input succeeds.
- Source and wheel distributions include the repository's MIT license text. Release CI verifies
  source-archive completeness and rebuilds/tests the archive with the optional adapter suites.
- Engine search and SIMD optimizations (+7–19% QPS on interleaved A/B benchmarks with identical
  results): 4-way unrolled AVX2/AVX-VNNI/AVX-512/F16C accumulators, zero-branch specialized
  `search_layer` dispatch, 8-byte inline stack `Beam` with branchless binary search, transposed
  PCA outlier projection (`nav_basis_t_`), sliding-window multi-line rerank prefetch with max-heap
  early stopping and `partial_sort`, and sharded word-tracked `VisitedPool`.
- Engine correctness, concurrency and memory fixes: release/acquire node publication (`ready_`)
  preventing concurrent `add()`/`exact_search()`/`get_vector()` races; 8,192 cache-line-padded lock
  stripes replacing per-node mutex arrays; contiguous `TombstoneBeam` eliminating the 1-tombstone
  cliff; exact full-vector scanning for `FilterStrategy::Exact` on quantized/`nav_dim` indexes;
  outlier splitting in `project_query()`; native C++ filtered BM25 (`TextIndex.search(filter=...)`
  and `epzero.hybrid_search(filter=...)`); safe live `Index.add()`/`reserve()` growth with
  `RecallGuard` attached; `SyncMode::Batch` and replica WAL pre-validation fixes; Windows-safe
  atomic publication in `epzero-collection embed`; and removal of duplicate vector buffers and
  load-time rebuilds across the LangChain, LlamaIndex and Haystack adapters.
- Experimental cluster fixes: 256 MiB gRPC send/recv limits on peer snapshot channels and router
  dials, thread-safe shard assignment status, context-aware write retries and graceful shutdown.

Legacy and version-1 Collection snapshots remain readable. Upgrading their saved metadata is
one-way for older clients: retain a coordinated backup before saving with this candidate.
These guarantees concern cooperating processes and local filesystem snapshots, not a document
WAL, shared multi-writer service, power-loss certification or network-filesystem durability.
The changes do not establish a generally superior ANN repair algorithm or a service latency SLA.

## 0.6.0

Indexes that keep growing without leaving their newest vectors behind; 4-bit codes; walks on principal
directions chosen by measurement (opt-in); faster builds; a deeper re-rank at k = 100; and a library that
refuses the usual first-time mistakes with a clear message. Files written by 0.5 load unchanged.

**Indexes that keep growing.** A vector inserted late has had no time to gain incoming links from
later arrivals, so the newest vectors of a grown index are found less often than in a rebuild.

- `extra_backlinks` (Python: `Index(..., extra_backlinks=8)`, `epzero.build(..., extra_backlinks=8)`;
  C++: `HnswParams::extra_backlinks`): each insertion also asks that many of its closest construction
  candidates that it did not choose to link to it. Off by default; not saved with the index, so
  `index.set_extra_backlinks(n)` sets it again after `load()`.
- `index.refine_links(ef=..., first=n)`: reconnects only the vectors inserted from position `n` on, for
  a checkpoint after a batch of additions. It returns the number of vectors refined. `around=True` also
  refines the older vectors those link to, so that they can choose the new ones beside them.
- Both are opt-in. A one-off build doesn't change. Together (8 extra links, each batch refined at a beam
  of 100) they removed the newest vectors' extra misses on a growing collection for about 9% more
  insertion work.

**4-bit codes.** The graph walk can score 4-bit codes instead of 8-bit ones: half the bytes per scored
node, on the same per-dimension ranges at 16 levels, with the full vectors re-ranking more of the beam.

- `epzero.build(..., code_bits=4)` builds the graph on 8-bit codes as before and walks it on 4-bit ones.
  They were 25-43% faster on GooAQ and Yahoo (walks over every dimension) and slower on most walks on
  principal directions and on CLIP and ALIGN image vectors (Xeon Gold 6226), so the default stays 8 bits.
- `measure_code_bits=True` calibrates and times the walk at both widths on the same graph and keeps 4 bits
  only where they reach the recall target at least 3% faster (`index.plan.reasons["code_bits"]` gives both
  timings). Opt-in: its choice was within 3% of the better one on 9 of 12 datasets, but 24% slower on GooAQ
  at k = 10, where the two tied at calibration. Below 128 codes per vector it keeps 8 bits without trying.
- `index.set_code_bits(4)` (C++: `HnswIndex::set_code_bits`) converts a built index in place, keeping
  the graph, and back with `set_code_bits(8)`. 4-bit codes need the full vectors (the default).
- Integer kernels for AVX2, AVX-VNNI, AVX-512 VNNI and NEON (base ARMv8, no dot-product extension needed);
  WebAssembly uses a scalar kernel for 4-bit codes, so there the planner's timing keeps 8 bits.
- Saved with the index as a storage flag; builds before this one refuse such a file instead of misreading it.

**Walking on the right directions, chosen by measurement (opt-in).**

- `check_walk=True`: with your own `queries=`, if they look unlike the data (as `check_queries` judges, on a
  sample before the build), the build times the variance rule's walk on principal directions against no walk,
  on 50,000 rows, and keeps the faster. On COCO (text queries against image vectors) the rule's 128-direction
  walk never reached recall 0.95 (beam width 4096); with the check, no walk reached it at 128, for 26% more build
  time on a private system. On the full set on a Xeon Gold 6226 the highest recall rose from 0.76-0.82 to 0.996, for 1.5x
  the build time (25 to 38 s). Queries like the data skip the trial (AG News: build time unchanged).
- `measure_nav=True`: the number of directions itself by trial indexes on 100,000 rows (none, 128-512 and the
  rule's), timed on your queries or on held-out rows. On eight datasets it chose the count that was fastest on
  the full data, or within 5% of it, 15 times out of 16 (Xeon Gold 6226, round 14), but it costs 2-3.5x the build
  time, so it stays opt-in.

**Searching deeper at k = 100.** With the walk on principal directions, the early-stopping re-rank with
full vectors now scores up to max(`rerank`, `ef`) candidates instead of `rerank`: at k = 100 a wide beam
holds true neighbours past the first 300. Highest recall at k = 100 rose from 0.987 to 0.999 on AG News,
0.970 to 0.999 on arXiv and 0.910 to 0.995 on GIST1M; at k = 10 the early stop ends the re-rank first,
and speed is unchanged within 1-2%.

**Faster builds.**

- Building with 16-bit full vectors (`half_vectors=True`) and no walk on principal directions widened each
  stored vector to floats one value at a time for every pair the build compared; it now uses F16C or NEON.
  Such a build took 2.6x as long as an 8-bit one on 300,000 AG News vectors (1.7x on GooAQ, 24 cores); now 1.01x,
  and 0.68-1.02x on nine datasets on a Xeon Gold 6226 (GooAQ 0.82x). 16-bit vectors stay opt-in: they cost up to
  0.006 recall at 10 neighbours on some text embeddings.
- A build that also times 4-bit codes computes its calibration queries' exact neighbours once, not twice.
- `refine_ef=` sets the refine pass's beam width (by default efConstruction with a walk on directions, half
  of it without).

**Friendlier for a first-time user** (found by installing from PyPI and trying the usual mistakes):

- Vectors or queries holding a NaN or an infinity are refused with the row and column (`ValueError: row 42
  contains NaN (column 5)`). Before, such data built an index that calibrated to its widest beam and returned
  noise. C++: `HnswIndex::add` throws `std::invalid_argument`, and `Database` refuses them before they reach
  its log. A log written by an older version that holds such a vector still opens: the vector is skipped
  and counted in `recovery()["skipped"]`, on a replica too.
- Metric names other libraries use are accepted, in any case: `"euclidean"` and `"l2sq"` for `"l2"`, `"dot"`,
  `"inner_product"` and `"mips"` for `"ip"`, `"angular"` and `"cos"` for `"cosine"`.
- `save`, `load` and `Database.open` take any path-like object (`pathlib.Path`), not only strings.
- A negative `k`, `ef` or `rerank` gets `ValueError: k must be 0 or more` instead of a pybind11 cast error.
- `search` documents what fills a short result: label -1 and distance inf.

**Retrieval evaluation** (`epzero.ir`): run files keep full score precision; qrels with a non-integer or
non-finite grade, or a duplicate judgment, are refused with the file and the offending value; `evaluate(...,
population=...)` chooses which queries count (`"positive"`, the default and the earlier behaviour, `"judged"`,
or `"explicit"` with `query_ids=`), and a query missing from the run scores 0.

## 0.5.0

An index that stays accurate as its data changes, fixed in place; metadata and keyword search in the
engine; LlamaIndex and Haystack beside LangChain; retrieval evaluation; and Windows. Files written by
0.4 load unchanged.

**Staying accurate after the build.**

- `index.recalibrate(queries)` (C++: `epzero::recalibrate`): re-measures the beam width for the
  recall target on real queries and saves it in the profile, without rebuilding.
- `index.health()` (C++: `check_health`): live and deleted vectors, growth since calibration, and how
  much of the data the principal directions still capture, with advice in plain words: compact,
  recalibrate, or rebuild.
- `RecallGuard(index)` takes its target and starting beam width from the profile.
- `index.check_queries(queries)` (C++: `check_queries`) says whether queries look like the data: text
  queries against image vectors sit 2.2-2.3× farther from their nearest neighbours than rows of the data,
  against 0.99-1.09× for queries like the data, and recall calibrated on the data then falls to 0.74-0.80
  for a 0.95 target. Its advice: `recalibrate(queries)`, which restored 0.945-0.958 on VIBE's
  text-to-image sets.
- `index.requantize()` (C++: `HnswIndex::requantize`, then `refine_links`): for vectors added since the
  build that lie outside the ranges the 8-bit codes were fitted on. It refits the ranges on the live
  vectors, re-encodes them and reconnects the graph, in about half a rebuild's time; after a 4 sd drift
  it brought the beam width for recall 0.95 from 200 back to a rebuild's 12. `health()` reports
  `code_error` and advises it above 0.01.
- `index.get_vector(label)` returns a stored vector.

**Information retrieval.** `epzero.ir`: a `Collection` of documents with string ids, retrieved by vector,
by keyword (BM25) or both (reciprocal rank fusion), growing and shrinking after the build; TREC run files
in and out; relevance judgements in TREC or BEIR form; nDCG@k, MAP, recall, precision and MRR, matching
trec_eval (tested against it); and a BEIR dataset loader.

**Stemming.** `TextIndex` reduces English words to their Porter stems, so "connections" matches
"connected" (`stemmer="none"` keeps words as written). It is the reference implementation's algorithm,
the one Lucene and Anserini use, and agrees with NLTK's on all 39,011 words of SciFact's and NFCorpus's
vocabularies. nDCG@10 for BM25 went from 0.660 to 0.688 on SciFact and from 0.305 to 0.321 on NFCorpus
(BEIR's Anserini baselines: 0.665 and 0.325), and for hybrid search with all-MiniLM-L6-v2 from 0.682 to
0.713 and from 0.344 to 0.354. Stemmed text indexes are saved as text format 2; files saved before load
unstemmed, as they were written.

**Fixes.** `hybrid_search` searched with a fixed beam width of 64 and the default re-rank, ignoring the
index's calibrated profile; it now uses the profile unless `ef` is given. Calibration could settle on a
beam width below k, which only k-sized searches had measured.

**File format 5.** Indexes with a profile or 16-bit vectors are written as version 5; 0.4's version 4
files are still read (a file written by 0.4.0 is part of the test suite). See `docs/file-format.md`.

**Indexes grow.** `add()` no longer fails when an index is full: it grows the capacity (at least
doubling), copying the nodes and keeping the graph; `index.reserve(n)` and `index.capacity` do it ahead.
The LangChain, LlamaIndex and Haystack stores, which rebuilt their whole graph each time they filled, now
grow in place: loading 40,000 documents in batches of 100 went from 6.0 s to 3.4 s. Searches on other
threads wait for a growth, which moves the index's memory; with a RecallGuard attached, growing must be
done beforehand with `reserve()`.

**Metadata in the engine.** `epzero.Metadata` (C++: `MetadataIndex`) keeps str, int, float and bool fields
per label, with an inverted index per field and ordered numeric values, and `select(where)` returns the
labels that pass ({field: value}, {field: [values]}, or `$eq`, `$ne`, `$in`, `$nin`, `$gt`, `$gte`, `$lt`,
`$lte`, `$exists`) for a filtered search. The LangChain store now runs dict filters there instead of
checking every document in Python. Saved in its own file format, fuzzed in CI.

**Memory.** `half_vectors=True` keeps the full vectors as 16-bit floats: about half an index's memory,
at some speed (up to 17% on GIST1M) and recall (0.003-0.004 on OpenAI embeddings), so never chosen
automatically. Full-precision search is 4-9% faster, as vector addresses are resolved once per query.

**LlamaIndex.** `epzero.llamaindex.EpzeroVectorStore` (`pip install "epzero[llamaindex]"`): nodes with
their text and metadata, filters in the engine, `delete_ref_doc`, and persistence.

**Haystack.** `epzero.haystack.EpzeroDocumentStore` and `EpzeroEmbeddingRetriever`
(`pip install "epzero[haystack]"`): Haystack filters in the engine where the answer is provably the same,
and Haystack's document-store test suite passes.

**Windows.** The engine builds with MSVC and its tests run on Windows in CI; wheels for Windows (x64).

**Easier to read.** `Index`, `Metadata`, `TextIndex` and `Database` print what they hold (size, metric,
compression, calibrated beam width), and shape and name errors say what was passed.

## 0.4.0

**Automatic configuration.** `epzero.build(vectors, metric=...)` (C++: `epzero::build_auto` in
`epzero/auto.h`) configures an index from its data and the machine it is built on:

- From the data: 8-bit codes, whether to walk the graph on principal directions (at 256 dimensions or
  more, when few directions hold most of the variance), the build passes, the re-rank, and the beam
  width (`ef`) that reaches a recall target, calibrated on rows held out of the graph or on queries
  you pass (`queries=`).
- From the machine: the prefetch setting, timed on this CPU, and every core.
- Measured on an Intel Xeon Gold 6226 and an AMD Threadripper PRO 9985WX: as fast as hand-tuned
  settings (within 1-5%), recall 0.949-0.957 on real queries for a 0.95 target, and 1.3-4.1× Glass's
  queries per second on GIST1M, OpenAI DBpedia and DEEP10M.
- Every setting can be fixed instead (`epzero.build(vectors, nav_dim=0, M=32)`, or `epzero.plan()`,
  edit, build). `index.plan` shows each setting and why it was chosen.
- The choices are saved inside the index (`IndexProfile`, file format v4), and `search()` uses them
  when called without settings. A loaded index re-applies its prefetch setting only on the same kind
  of CPU (`epzero.machine()` names it).

**Faster search and builds.**

- `nav_dim`: walk the graph on 8-bit codes of principal directions, re-ranking with the full vectors.
  With the other changes here, 2.8-4.2× Glass's queries per second on GIST1M and 1.6-2.7× on OpenAI
  DBpedia embeddings at equal recall, on Intel and AMD servers.
- `refine_links()`: a second build pass in which every node searches the finished graph and
  reconnects; `fill_free_links()` gives free link slots to two-hop neighbours.
- `fast_build`: build on the 8-bit codes.
- `rerank_z`: stop the re-rank early once the remaining candidates can't reach the top k.
- Queries are projected onto principal directions on the integer kernel; the AVX2 and AVX-VNNI integer
  kernels finish with vector loads instead of a scalar tail.
- The prefetch tuner can fetch a record's every cache line; on a Xeon Gold 6226 that was worth up to
  1.7× on some datasets.
- PCA runs as blocked matrix products (choosing directions 5× faster on GIST1M), training runs on
  every core, and index memory is zeroed on every core, which spreads it across NUMA nodes.

**Fixes.**

- `Database`: a write that could not be applied (the database full, or not yet trained) was written to
  the log first, after which every open failed replaying it. Writes are now checked before they are
  logged, and replacing a vector in a full database frees its slot before compacting.
- `RecallGuard` searched, and measured its reference, with the default re-rank depth; it now uses the
  index's own settings and re-ranks the reference's whole beam. `explain()` and `trace()` likewise.
- The LangChain store copied every stored vector on each add (quadratic in the store's size).
- `pip install epzero` from source failed on machines with gRPC installed: it tried to build the
  cluster node, whose protocol files aren't in the package.

**Compatibility.** Indexes without a profile are still written in the format older versions read
(v2, or v3 with principal directions); automatically configured ones are v4, which 0.3 cannot load.
`search()`'s `k`, `ef`, `rerank` and `rerank_z` now default to the index's profile, which for an index
built by hand is the old defaults (10, 64, 2 × k, off).

Earlier releases are described by their git tags (`v0.2.0`, `v0.3.0`).

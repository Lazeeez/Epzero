# Known limitations and trade-offs

What Epzero 1.2.0 does not do well, or does only with a trade-off, as of 7 December 2026. Each item says what was
measured, on what, and what to do about it. Losses against other libraries are also listed run by run in the
[scoreboard](scoreboard.md); the [performance log](performance.md) has the measurements.

## Speed

- **Text embeddings at recall 0.90-0.95.** Glass's 4-bit walk is faster there: Epzero 0.64-0.96x on most VIBE text
  sets (DBpedia and, at 0.95, Simple Wikipedia excepted), 0.63-0.68x on GooAQ at every recall, and 0.51-0.87x at 100
  neighbours on most text sets at 0.95 (round 14, Xeon Gold 6226). Epzero leads at 0.98-0.99, on the classic
  benchmarks and on text-to-image search. *Trade-off:* Epzero's default walk uses 8-bit codes on principal directions,
  which reaches high recall cheaply but spends more per step than a 4-bit walk at moderate recall. 4-bit codes
  (`code_bits=4`, or `measure_code_bits=True` to time both) help full-dimension walks: on GooAQ they bring Epzero
  from 0.65x of Glass's 4-bit walk to 0.92x, on Yahoo from 0.89x to 1.12x (round 17, k = 10, recall 0.95). On
  direction walks 4-bit codes lose ranking accuracy; since 1.1.0 `code_bits=4` rotates the directions, which
  made 4-bit walks 1.03-1.17x faster on the four datasets measured and lets GIST reach 0.97, but there they are still a
  per-dataset choice against the 8-bit default (0.95-1.08x on AG News, arXiv and DBpedia, 0.36x on GIST).
  `measure_code_bits` times rotated 4-bit walks against unrotated 8-bit walks whenever principal directions are used.
  Since 1.2.0, on flat high-dimensional spaces (`nav_dim == 0`, `dim >= 256`) at moderate recall (`<= 0.96`), `epzero.build`
  automatically selects 4-bit SQ8 codes (override with `code_bits=8`), and `Quantization::RaBitQ` with `code_bits=4`
  supports zero-rerank compressed-only indexes (`keep_vectors=False`, ~7.5x RAM reduction).
- **Most published server numbers predate 1.1.** Rounds 16 and 17 measured 1.0.1 on a Xeon Gold 6226 (the same
  default walk as 1.1.0; 1-17% faster than 0.6.0 in round 15). The other server results, on Gold 6226, EPYC 7513
  and Threadripper, were taken on 0.3-0.6 and are being rerun on 1.1.0.
- **Per-dataset tuning in the classic comparisons.** The GIST1M, DBpedia, DEEP10M and GloVe-100 headline results use
  each dataset's best settings, chosen on the queries they are measured on; `epzero.build` with no settings is
  reported separately (it matched hand-tuned settings within 1-5% in round 7).
- **Builds.** 0.4-0.8x the time of Glass's full-precision build, but 1.1-2.2x the time of Glass's 4-bit build,
  and 2.5-5.5x on text-to-image sets where `build` also checks the walk on your queries (round 16, Xeon Gold 6226,
  12 datasets at k = 10 and 100). The refine pass, fill-after and calibration cost the difference; each can be
  turned off (`refine=False`, `fill_after=False`, a fixed `ef`), at some speed at a given recall.

## Recall and quality

- **Calibration is an estimate.** `epzero.build` calibrates the beam width on held-out rows or on your queries.
  That estimates average recall on similar queries; it is not a per-query guarantee and says nothing about queries
  unlike the sample.
- **Averages hide who is missed.** In incrementally grown graphs the newest vectors can be found less often than the
  oldest, by about 1-3 points of miss rate in our measurements, while the average recall barely moves. Extra
  back-links (`extra_backlinks`) and `refine_links(first=...)` reduce this at extra insertion cost; they are opt-in,
  because whether they beat a wider search or a rebuild at the same cost is still being measured.
- **GloVe-100 tops out below 0.98** with the graph sizes tried (0.955 in VIBE's runs, whose grid stops at M 32; about
  0.97 at 10 neighbours with M 16). For comparison, hnswlib reaches 0.986 there only at M 96; larger graphs for
  Epzero on GloVe are not yet measured.
- **Half-precision vectors** (`half_vectors=True`) halve the largest part of the index but cost 0.003-0.015 recall on
  some datasets and are therefore opt-in.

## Queries from a different distribution

- Walking on principal directions learned from the data fails for queries from a different distribution (for
  example text searching image vectors: recall tops out below 0.90 on COCO). Pass sample queries to `epzero.build`
  (`queries=...`) and set `check_walk=True`, which falls back to a full-dimension walk when the direction walk does
  not help them. Without sample queries Epzero cannot detect the shift.

## Persistence and concurrency

- **Two persistence modes for Collections.** `Collection.build()` / `save()` / `load()` use atomic generation
  snapshots without a per-document WAL; pass `save(folder, if_unmodified=True)` for optimistic conflict detection
  so independent readers cannot silently overwrite each other. For crash-safe incremental durability, use
  `epzero.Collection.open(folder, dim=..., text=...)` (or migrate any snapshot with `Collection.to_durable(folder)`),
  which pairs `epzero.Database` (CRC32C WAL + auto-grow + online compaction + filtered search + `health()` /
  `refine_links()` / `set_extra_backlinks()`) with an exclusively locked, auto-checkpointing CRC32-framed
  `docs.wal` and atomic `checkpoint()`.
- **RAM-resident working set.** Epzero OSS loads the entire index into RAM (`Database` and `Collection` do not
  page vectors off disk with mmap). Compaction and snapshot migration temporarily need memory for both the old
  and new graphs.
- **Durability boundaries.** Atomic generation saves and WAL fsyncs survive process crashes and torn WAL tails;
  unbuffered power loss on consumer drives and network filesystems (NFS/SMB) are not certified.
- **Single-writer maintenance lock.** Concurrent readers run lock-free across threads via a shared reader lock
  with a persistent thread pool, while mutations (`add`, `remove`, `compact`, `retrain_nav`, `refine_links`)
  serialize on the writer lock. `Database::compact()` rebuilds the compacted graph off the read lock and swaps
  atomically.
- Snapshot parsing is bounds-checked and fuzzed, but loading untrusted files is not a security boundary.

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
- **Multi-modal & GPU support:** Epzero 1.2.0 includes native `SparseIndex` (Block-Max WAND for SPLADE/BGE-M3/BM42),
  `MultiVectorIndex` (ColBERT/ColPali MaxSim in FP32 or 4x SQ8), `BinaryIndex` (32x bit-packed Hamming HNSW with
  hardware POPCNT), direct `Index.add_int8()`, a zero-dependency HTTP/REST server (`epzero-serve` / `EpzeroServer` with
  OpenAPI 3.0 and Bearer auth), and an optional native CUDA C++ GPU backend (`EPZERO_BUILD_CUDA=AUTO|ON|OFF`:
  `GpuIndex` FP32/FP16 Tensor-Core GEMM + `GpuHnswIndex` warp-cooperative graph traversal + GPU PCA/exact-kNN offload).
  GPU acceleration requires an NVIDIA CUDA GPU and CUDA Toolkit (`nvcc` + `cuBLAS`); CPU-only builds compile cleanly
  without CUDA.
- The distributed cluster (`epzero-node` / `epzero-router`) and browser demo are experimental and outside the
  1.2 support contract; `epzero-node` supports `--quantization none|sq8|rabitq`, `--nav-dim`, `--code-bits`,
  `--half-vectors`, `--auth-token`, and `--tls-cert`/`--tls-key`, and auto-grows shards by default (`--no-auto-grow`
  to opt out), but there is no Raft consensus or automatic failover.
- Embedding models, chunking and relevance quality are the application's responsibility; `epzero.ir` evaluates
  retrieval but does not choose a model.

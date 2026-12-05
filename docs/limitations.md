# Known limitations and trade-offs

What Epzero 1.0.1 does not do well, or does only with a trade-off, as of 5 December 2026. Each item says what was
measured, on what, and what to do about it. Losses against other libraries are also listed run by run in the
[scoreboard](scoreboard.md); the [performance log](performance.md) has the measurements.

## Speed

- **Text embeddings at recall 0.90-0.95.** Glass's 4-bit walk is faster there: Epzero 0.64-0.96x on most VIBE text
  sets (DBpedia and, at 0.95, Simple Wikipedia excepted), 0.63-0.68x on GooAQ at every recall, and 0.51-0.87x at 100
  neighbours on most text sets at 0.95 (round 14, Xeon Gold 6226). Epzero leads at 0.98-0.99, on the classic
  benchmarks and on text-to-image search. *Trade-off:* Epzero's default walk uses 8-bit codes on principal directions,
  which reaches high recall cheaply but spends more per step than a 4-bit walk at moderate recall. 4-bit codes
  (`code_bits=4`, or `measure_code_bits=True` to time both) help full-dimension walks; on direction walks they lose
  ranking accuracy, which a rotation of the directions recovers (branch `nav-rotate`, not released: on a laptop it
  makes 4-bit direction walks 1.06-1.43x faster, but still 0.81-0.87x of the 8-bit default; a server round decides).
- **Measurements predate 1.0.** The published server numbers were taken on 0.5 and 0.6. 1.0.x added SIMD and
  allocation work (+7-19% QPS on a laptop A/B) and concurrency fixes, but no server round has measured 1.0.x yet.
- **Per-dataset tuning in the classic comparisons.** The GIST1M, DBpedia, DEEP10M and GloVe-100 headline results use
  each dataset's best settings, chosen on the queries they are measured on; `epzero.build` with no settings is
  reported separately (it matched hand-tuned settings within 1-5% in round 7).
- **Builds.** Comparable to or faster than Glass's full-precision build, but up to about 1.5x slower than Glass's 4-bit
  build on some text sets (the refine pass, fill-after and calibration cost the difference).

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

- Collections are an embedded library and CLI, not a database service. There is no per-document write-ahead log;
  writers must coordinate (the CLI locks a whole load-update-save); two independently loaded collection objects can
  overwrite each other's saves.
- Atomic generation saves survive a process exit; power loss and network filesystems are not certified.
- Compaction and migration temporarily need memory for both the old and the new structure.
- Snapshot parsing is bounds-checked and fuzzed, but loading untrusted files is not a security boundary.

## Scope and platforms

- Supported wheels: CPython 3.10-3.13 on Linux x86-64 and ARM64 (manylinux_2_28), macOS 13.3+ (Intel and Apple
  Silicon) and Windows x86-64. Other platforms need a source build and are untested.
- The distributed cluster and the browser demo are experimental and outside the 1.0 support contract.
- Embedding models, chunking and relevance quality are the application's responsibility; `epzero.ir` evaluates
  retrieval but does not choose a model.

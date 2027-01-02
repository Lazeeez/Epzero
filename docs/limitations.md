# Known limitations and trade-offs

[Documentation](README.md) · [Support matrix](python-1.0-contract.md#tested-distribution-matrix) · [Deployment](collection-deployment.md)

These notes cover OSS 1.4.1 and identify measurements from the 1.5.0 development branch. See the [Xeon Gold 6226 comparison](server-cpu-20261213.md) and the [CPU pilot](fashion-cpu-20261212.md) for measured operating points.

For the current development branch, see [testing sharded retrieval up to 100M rows](scaling.md).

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

**Growth maintenance**

- **It blocks other changes** while it works on the graph, and has no limit on time or peak memory. The
  [deployment guide](collection-deployment.md) covers the optional tail limit and the check before compaction.
- **It does not measure recall.** Test that separately with representative queries. In one check that grew an index from 200
  to 400 vectors, the first pass visited 394 nodes, including older neighbors, and an immediate second pass visited none.
- **`samples == 0` in a RecallGuard report means "not measured yet".** Changing the search effort starts a new sampling
  window, so this can appear even after `drain()` completes.

## Search quality and resource use

- **Workload matters.** The pilot uses Euclidean distance and one CPU. Index size, memory bandwidth, filtering and thread count can change the ordering. The measured batch throughput cannot predict concurrent service latency.
- **Recall targets are estimates.** Calibrate on representative data and evaluate on a disjoint sample. Report the achieved recall, including settings that miss the target. Recheck after embedding or workload changes.
- **Monitor new items separately.** Track recall by insertion cohort alongside global recall, and inspect `in_degree_stats()` (`tail_ratio`, `low_frac`) as a zero-query arrival-starvation signal. Try `repair_tail()`, `extra_backlinks`, or targeted `refine_links` on a copy and measure update cost. Growth recalibration needs sufficiently large batches. For small writes check `health()` and schedule recalibration.
- **Compression changes the trade.** A smaller code can save memory yet require more graph visits. Reranking can improve ordering among visited candidates. Quantify recall loss before dropping the original vectors.
- **Distribution shift.** Evaluate uncommon, filtered and cross-modal queries separately. Test a full-vector baseline and monitor the rate of automatic fallback. Reassess after compaction or an embedding-model change.
- **Cross-modal search needs sample queries at build time.** The planner calibrates on rows of the data unless you pass `queries=`. When text queries searched image vectors, an index calibrated on the data for a 0.95 target reached only 0.74 to 0.80. Pass a sample of real queries to `epzero.build(..., queries=...)`, or call `index.check_queries(queries)` and then `index.recalibrate(queries)`, which restored 0.945 to 0.958 on the VIBE text-to-image sets. On COCO the default reduced-dimension walk could not reach 0.95 at any beam width; add `check_walk=True` there.

## Persistence

- **Snapshots do not protect each write.** `Collection.build()`, `save()` and `load()` replace the whole snapshot at once
  and keep no log per document. Pass `save(folder, if_unmodified=True)` so that two processes cannot silently overwrite
  each other. When every acknowledged write must survive a crash, use `epzero.Collection.open(folder, dim=..., text=...)`,
  or move a snapshot over with `Collection.to_durable(folder)`.
- **A durable checkpoint is not one file.** It writes several index files and then advances the document sequence.
- **The whole index is in memory.** OSS does not map vectors from disk. Compaction and snapshot migration need room for the
  old and the new graph at the same time.
- **Power loss is not certified** on consumer drives, and neither are network file systems (NFS, SMB). Snapshots and
  synced logs do survive a process crash and a half-written end of the log.
- **Do not load files from people you do not trust.** The readers check sizes before they allocate memory, which rejects
  truncated and oversized files, but they are not a security sandbox.

## Concurrency

- **Searches run at the same time but are not lock-free.** They share a reader lock and a pool of threads.
- **Operations on one Collection take turns**, in Python and over REST. A batch query can still use several threads. If you
  use the raw index objects directly, coordinating them is up to you.
- **Adding vectors allows searches and other adds to continue**, until the index has to grow. Growing takes the exclusive
  lock, so reserve capacity up front if that pause matters.
- **Maintenance blocks changes.** `compact`, `retrain_nav` and `refine_links` run one at a time with other writes.
  `Database::compact()` builds the new graph without blocking searches and then swaps it in.
- **Mixed load changes latency and recall.** In a local Linux/WSL AVX2 run on the 1.5.0 branch with one million synthetic clustered 32D vectors,
  four readers measured 35,322 searches/s at 236 µs p99. With two writers they measured 17,936 searches/s
  at 630 µs p99 and 37,945 writes/s. The separate delete/reinsert cycle reclaimed 10,000 slots in 8.36 s
  of compaction. Recall@10 fell from 0.761 to 0.726 across that rebuild on 100 queries at ef=256.
  On the same rebuilt graph, ef=512 recovered 0.762 at 4,700 single-threaded searches/s, down from 7,619.
  At ef=1024 recall reached 0.780 at 2,563 searches/s. Recheck recall
  after maintenance and tune search breadth on your own queries. This short, in-memory run excludes network
  and durable storage overhead. Reproduce with the [churn benchmark](../engine/bench/bench_churn.cpp)
  using `--synthetic --n 1000000 --dim 32 --queries 100 --M 8 --efc 32 --ef 256 --threads 4 --readers 4 --writers 2 --seconds 8 --cycles 1 --churn 0.01`.

## Platforms, GPU and cluster

- **Wheels** cover CPython 3.10–3.13 on Linux x86-64 and ARM64 (manylinux_2_28), macOS 13.3 or newer (Intel and Apple
  Silicon) and Windows x86-64. Other platforms need a source build and are untested.
- **GPU search needs a source build**, an NVIDIA GPU and the CUDA Toolkit. The wheels are CPU only.
- **The cluster and the browser demo are experimental** and outside the [support contract](python-1.0-contract.md).
- **A shard with one copy left refuses writes by default.** With `-min-isr 0` the router accepts them with
  `replicated: false`, and they are lost if that node dies before the other copy catches up. See
  [read consistency](consistency.md).
- **Shards do not use Raft.** The router can use `etcd` to choose a leader among several routers, but the shards themselves
  have no replicated consensus.
- **Relevance is yours to check.** You choose the embedding model and how text is split. `epzero.ir` measures retrieval
  quality but does not pick a model.

For what each edition contains, see [included features](features.md).

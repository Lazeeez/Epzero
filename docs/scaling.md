# Check recall and durability at scale

Use the [shard benchmark](../engine/bench/bench_sharded.cpp) for a bounded-memory
test of a catalog that exceeds the space available for one graph. Start small.

```sh
cmake -S engine -B build/scale -DCMAKE_BUILD_TYPE=Release -DEPZERO_BUILD_BENCH=ON -DEPZERO_BUILD_TESTS=OFF -DEPZERO_BUILD_NODE=OFF
cmake --build build/scale --target bench_sharded --config Release -j 4
build/scale/bench_sharded trial-small 4 25000 384 4
build/scale/bench_sharded trial-large 100 1000000 32 6
```

On multi-configuration generators use the executable in the Release subdirectory.
The arguments are a new directory, shard count, rows per shard, dimensions and
worker count. All shards exist on disk before the first one reopens. The 100M
test needs about 21.2 GB of disk space, plus headroom. The benchmark removes
its snapshots on success. A failed run leaves them available for inspection.

- Each shard uses a separate FP32 L2 HNSW graph with M=8 and construction ef=32.
  Synthetic rows come from 64 overlapping clusters. Labels start above 2³².
- Each million rows includes 999 replacements and one retirement with a new ID.
  The benchmark verifies the changed vector values after reopening and checks a
  small filter containing duplicates, a missing ID and a retired ID.
- It scores 32 held-out queries against every current vector by brute force and
  merges the closest ten globally. It compares these with the merged approximate
  results at ef=64, 256 and 1024 on the same graphs.
- Search times sum individual shard searches per query. They exclude graph loading,
  network transit, merging and any request queue. The harness opens one shard at
  a time and submits a batch of queries. A production service needs its own
  routing, concurrency and tail latency measurements.
- Parallel insertion changes graph topology. These 32 queries are a smoke test.
  Repeat with representative queries and a larger sample before setting a recall target.

## Test your own catalog

Use the [catalog benchmark](../scripts/bench_catalog.py) in an environment with
this edition built from the same checkout. A sample directory holds float32
`vectors.npy` and `queries.npy` matrices of equal width and `sample.json` with
a metric such as `{"metric":"l2"}`. Use only data you can fit in memory alongside
the original and compacted graphs. The exhaustive reference pass scales with both
row and query count.

```sh
python scripts/bench_catalog.py sample --threads 4
python scripts/bench_catalog.py sample --threads 4 --quantized
```

The script appends the final 10% as a second batch, deletes and reinserts every
hundredth row, compacts and reopens. Reinsertion keeps vector values unchanged so
the original exact neighbors remain the reference. It measures label overlap at
ten results throughout and checks filter behavior after reinsert and reload.

The quantized test uses SQ8 with 64 navigation dimensions and keeps the original
FP32 rows for reranking. Provide a sample wider than 64 dimensions.

When recall stops improving as you increase ef, compare reranking 64 and 256
candidates at ef=256. This reads more full vectors per query and may increase
latency. Check query latency and memory use with your deployment's storage and
concurrency before adopting a setting.

### Example on real samples

The following recall@10 measurements use 300,000 rows, 1,000 queries,
M=16 and construction ef=96. Each corpus had 3,000 rows reinserted
before compaction and reload. For each query we compared labels against
an exhaustive search over the original FP32 vectors.

| Sample | FP32 ef=256 | SQ8 ef=256, default rerank | SQ8 ef=1024, default rerank | SQ8 ef=256, rerank=64 | SQ8 ef=256, rerank=256 |
|---|---:|---:|---:|---:|---:|
| SIFT 128D, L2 | 99.74% | 94.74% | 94.93% | 99.62% | 99.64% |
| GloVe 100D, inner product | 90.55% | 53.55% | 55.13% | 72.16% | 83.52% |

These SQ8 runs used 64 navigation dimensions. For k=10 the low-level default
reranked 20 candidates. On these samples, reranking more candidates helped
more than widening the graph search alone. For a 90% target the tested
GloVe configuration still fell short. Try full precision or a different
navigation width and check again with held-out queries.

## Immutable snapshots larger than one in-memory graph

`ShardedIndex` accepts a sliceable two-dimensional NumPy matrix. Memory-map
a float32 .npy file to avoid copying the full input into RAM. Row numbers are
global IDs. Keep their external document mapping with each generation.

```python
import numpy as np
import epzero

x = np.load("vectors.npy", mmap_mode="r", allow_pickle=False)
db = epzero.ShardedIndex.build("catalog", x, memory_bytes=2 * 1024**3,
                               rows_per_shard=500_000, threads=4)
print(db.verify())
q = np.load("representative-queries.npy", allow_pickle=False)
plan = db.calibrate(q[:200], k=10, target=0.95)
ids, distances = db.search(q[200:210], k=10, workers=2, **plan["search"])
print(ids)
```

Use at least 210 representative queries for this example. Calibrate on a
disjoint sample from evaluation. Calibration tries progressively larger
search beams and reranks compressed candidates using retained vectors. It
returns exact search if every measured beam misses the target. Test the plan
again after a distribution change or rebuild. A target is not a guarantee for
new queries. Pass `filter=[...]` to both calls for a filtered workload.

Each worker opens one graph at a time. Queries run across the shards and
merge by ascending distance and then label. An empty allowlist returns
padding. A filter containing at most 4,096 eligible labels within a shard
uses exact search on that shard. A large batch amortizes graph opening.
Repeated single queries can be I/O bound. Budget separately for the input
slice, training, allocator overhead, OS page cache and query scratch.
`memory_bytes` sizes build partitions using an estimate with headroom.
It does not enforce an RSS ceiling. Repartitioning additionally reads an
old shard. It preserves row labels while replacing the graphs.

### Recovery and rollback

```sh
epzero-shards build catalog vectors.npy --budget-mib 2048 --threads 4
epzero-shards verify catalog
epzero-shards calibrate catalog representative-queries.npy --target 0.95
epzero-shards repartition catalog --rows-per-shard 250000
epzero-shards activate catalog OLD_GENERATION --expected-generation NEW_GENERATION
```

Use a dedicated local directory. Each successful build or repartition
prints its generation. Only the final replacement of CURRENT changes what a
new reader opens. In-process readers pin the generation they opened.
Verify checks all file lengths and SHA-256 digests and opens each graph.
Ordinary opens check lengths and validate graphs as they load, skipping the
whole-file digest pass. Only load trusted snapshots. Back up a complete
generation directory, its manifest and its matching external ID map. Keep
CURRENT for a full-folder restore. Use verify before serving a restored
copy. Activation refuses a stale expected generation. Old and interrupted
builds retain disk space. Retire them only after readers have drained and
backups have been verified. This is an immutable local snapshot workflow.
For incremental acknowledged writes use a durable Collection.

### Repeatable recall measurements

Add three optional arguments to bench_sharded to set M, construction ef
and the number of held-out queries. For example, run
`bench_sharded trial 10 1000000 32 7 16 96 128`. The JSON includes all
three values. The extra links increase snapshot size and construction time.
Use the same work budget and dataset when comparing runs.

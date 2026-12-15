# Monitor recall and diagnose missed results

[Documentation](README.md) · [Quickstart](quickstart.md) · [Known limitations](limitations.md)

Graph search visits a subset of the index. A fast response can still miss a relevant record. Recall@k measures how many of the true nearest k records the search returned. Updates, selective filters and a change in query mix can all affect it.

Use the monitor to estimate quality, the guard to adjust search effort and the explainer to investigate one missing label.

| Tool | What it does | API |
|---|---|---|
| **Recall monitor** | Re-answers a small sample of real queries exactly, in the background, and reports live recall@k with a confidence interval, per traffic segment | `RecallMonitor`, `RecallGuard::report()` |
| **Recall guard** | Aims for a recall target by moving the beam width: wider as soon as measured recall falls short, narrower only on confident surplus. Optionally per query: each search stops once its answer settles | `RecallGuard`, `epzero.RecallGuard(per_query=True)` |
| **Miss explainer** | Answers "why wasn't this document returned?": filtered out, not near enough (the search was right), or missed by the walk, and then which beam width finds it | `HnswIndex::explain()`, `Index.explain()` |

## Using it

After [installing Epzero](quickstart.md#install), run this example with synthetic data.

```python
import epzero
import numpy as np

rng = np.random.default_rng(42)
vectors = rng.standard_normal((2048, 32)).astype(np.float32)
queries = rng.standard_normal((100, 32)).astype(np.float32)
index = epzero.build(vectors, metric="cosine")
guard = epzero.RecallGuard(index, target=0.95, sample_rate=0.1)
labels, distances = guard.search(queries, k=10)
print(labels.shape)
print(guard.report())
print(index.explain(queries[0], k=10, label=42, ef=64))
```

Expect `(100, 10)` for 100 queries with ten results each. Reports can vary because monitoring runs in the background. Check the sample count and the interval before drawing conclusions. A target of 0.95 does not guarantee every query will reach that recall.

The last line investigates label 42 for the first query. If the cause is `not-near-enough`, compare `exact_rank` with `k` before increasing search effort. A label outside the true top ten is not a missed neighbor.

The C++ API is the same (`include/epzero/recall.h`, `HnswIndex::explain`). Filtered searches are
monitored and steered separately, in bands of filter selectivity, because a 1% filter and an
unfiltered query need very different beam widths.

## How it works

**Reference quality.** Exact search scans live vectors satisfying the filter. A wider approximate search can reduce the monitoring cost, but it may share the same failures as the monitored search. Compare the reference against a sample of exact scans before trusting its estimates.

**Sampling that never slows search.** The guard dispatches traffic across five fixed selectivity
segments in a lock-free array (zero mutex or map lookup on the search path), takes every *n*-th
query via systematic sampling (a lock-free counter, no RNG), and hands a shared reference to any
compiled `SearchFilter` (zero-copy) to its background thread. The queue is bounded; when it's full,
samples are dropped rather than waited for. In Python, the background worker coordinates through the
index's shared reader lock (`RecallMonitor::Options::index_lock`), so `Index.add()` and
`Index.reserve()` can grow an index safely while a `RecallGuard` is attached.

**An honest interval.** Recall over a window of sampled queries is reported with an
empirical-variance Wilson-corrected interval (one continuous `[0, 1]` observation per query). Unlike
a plain normal-approximation interval, it stays meaningful near 0 and 1, where recall lives: when
every sample is perfect, it still says how sure that is, while reflecting actual per-query recall
variance rather than treating continuous recall@k as a 0/1 coin flip.

**A control rule that reacts to recall, not to uncertainty.** The guard widens the beam (×1.5) as
soon as the *measured* recall falls below the target, and narrows it (×7/8) only when the
interval's *lower* end clears the target by a margin; otherwise it holds, and after any change it
measures afresh. An earlier version widened whenever the lower bound fell short, which reacted to
small sample sizes rather than to recall and over-provisioned; this asymmetric rule fixed it.

**Explaining a miss.** `explain()` finds the label's exact rank among the vectors the search could
return. Rank beyond *k* means the search was right and the document simply isn't among the
nearest (an embedding or chunking question, not a search one). Rank within *k* means the walk
missed it: a traced search tells whether it was ever scored, and doubling the beam width shows how
much effort finds it.

## Validate on your workload

Split representative traffic into calibration and evaluation queries. Record the achieved recall against exhaustive neighbours at fixed intervals, per filter and per arrival cohort. Separately record CPU time spent on reference searches, the sample count, skipped samples and how often the guard changes the beam width. Use a fixed-width control on the same stream.

For an unfiltered search, `per_query=True` also lets a search stop when its answer stabilizes. This is a heuristic. Validate it separately on difficult queries. Monitor low-volume segments long enough to collect the required samples. Increasing the sample rate trades more CPU work for a shorter delay before changes are detected.

## Zero-query layer-0 in-degree diagnostics

Append-only chronological insertions can leave recently added nodes with fewer incoming layer-0 links than older nodes even when aggregate recall barely moves. Inspect layer-0 connectivity in a single $O(N M_0)$ scan without running queries:

```python
stats = index.in_degree_stats()
print(stats["tail_ratio"], stats["low_frac"], stats["zero_count"])

# Restore inbound links for recent low-in-degree nodes at zero extra RAM
report = index.repair_tail(
    budget_frac=0.10,
    scope="recent_indeg",  # or "recent_tail", "global_indeg"
    min_safe_indeg=4,
)
print(report["targets_repaired"], report["tail_indeg_before"], "->", report["tail_indeg_after"])
```

`index.health()` also exposes `low_indeg_frac` and `tail_indeg_ratio` alongside growth and deletion metrics, and `min_safe_indeg` prevents evicting edges into already sparse neighbors. See [Collection deployment](collection-deployment.md#degree-aware-tail-repair) for scheduled maintenance and REST server hooks.

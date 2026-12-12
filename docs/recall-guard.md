# Recall you can see, and keep

Approximate nearest-neighbor search is fast because it doesn't compare the query with every
vector: an HNSW search walks a graph and stops early. Its accuracy, *recall*, is whatever that walk
happens to find, and it depends on the data, on the queries, on deletes, and on filters. In
production, nobody measures it. Teams pick a beam width (`ef`) once, from a benchmark, and then
hope.

This is a problem people face now. Retrieval-augmented generation (RAG) puts a vector index in front
of every LLM answer, so a retrieval miss becomes a wrong or unsupported answer, and nothing reports
it. Indexes are updated continuously, filters (per tenant, per permission, per category) shrink the
searchable set, and the queries change as products and embedding models change. Each of these
moves recall, silently.

Epzero makes recall observable and controllable, with three parts:

| | What it does | API |
|---|---|---|
| **Recall monitor** | Re-answers a small sample of real queries exactly, in the background, and reports live recall@k with a confidence interval, per traffic segment | `RecallMonitor`, `RecallGuard::report()` |
| **Recall guard** | Holds a recall target by moving the beam width: wider as soon as measured recall falls short, narrower only on confident surplus. Optionally per query: each search stops once its answer settles | `RecallGuard`, `epzero.RecallGuard(per_query=True)` |
| **Miss explainer** | Answers "why wasn't this document returned?": filtered out, not near enough (the search was right), or missed by the walk, and then which beam width finds it | `HnswIndex::explain()`, `Index.explain()` |

## Using it

```python
import epzero

index = epzero.Index(dim=768, max_elements=1_000_000)
index.add(vectors, threads=16)

guard = epzero.RecallGuard(index, target=0.95, sample_rate=0.01)
labels, distances = guard.search(queries, k=10)          # serves at the current beam width
guard.report()
# [{'segment': 'unfiltered', 'ef': 72, 'changes': 3, 'samples': 1000,
#   'recall': 0.957, 'lower': 0.944, 'upper': 0.968}]

index.explain(query, k=10, label=4217, ef=64)
# {'cause': 'search-missed', 'exact_rank': 6, 'scored': False, 'ef_needed': 128, ...}
```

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

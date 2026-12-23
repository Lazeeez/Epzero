# CPU search on Intel Xeon Gold 6226 · 13 December 2026

[Documentation](README.md) · [Quickstart](quickstart.md) · [Known limitations](limitations.md)

We measured OSS 1.3.0 and Pro 1.4.0 on Intel Xeon Gold 6226 with one search thread. Each number is median batch QPS across three builds. Each build had to reach at least 95% recall. A dash means fewer than three builds qualified. Bold marks the highest observed median.

| Dataset | k | OSS auto | Pro auto | Pro SAH4-half | Glass | Glass SQ4 | hnswlib | FAISS HNSW |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| COCO | 10 | 1,512 | **1,526** | 1,290 | — | — | 1,103 | 1,044 |
| COCO | 100 | 1,073 | 1,056 | 656 | **1,282** | — | 800 | 746 |
| GIST | 10 | 3,078 | **3,207** | 3,088 | 467 | — | 282 | 210 |
| GIST | 100 | 1,110 | 1,169 | **1,560** | 458 | — | 155 | 146 |
| GooAQ | 10 | 15,777 | 15,261 | **16,613** | 14,325 | 16,320 | 4,685 | 4,313 |
| GooAQ | 100 | 4,475 | 4,370 | 4,854 | 2,865 | **5,394** | 1,464 | 1,753 |

**Choosing a configuration.** OSS auto exceeded hnswlib and FAISS HNSW in all six comparisons at this floor. Pro SAH4-half was fastest on GIST at k=100, but trailed both auto modes on COCO at that depth. Glass SQ4 led GooAQ at k=100 and Glass led COCO at k=100. These are maintainer measurements. The versions measured are OSS 1.3.0 and Pro 1.4.0, not the current releases. The methods reached different recall levels, settings were chosen on the same queries that are reported, and small differences can change across builds.

[All 1,432 settings and 7,160 timed batches](../web/public/benchmarks/server-130-140-sweeps.csv) · [168 summaries and per-build QPS](../web/public/benchmarks/server-130-140-summary.csv) · [Interactive table](https://epzero.dev/benchmarks)

## Results at a 0.95 recall floor

Throughput, recall and latency are separate medians of the selected operating points. Build time includes every build, including misses. The p99 column measures individual query latency on 500 queries. Batch QPS measures 1,000 queries in a single call. Neither measures concurrent service throughput.

### COCO

| Configuration | k=10 QPS | Recall | p99 ms | Build s | k=100 QPS | Recall | p99 ms | Build s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OSS auto | 1,512 | 0.96020 | 1.103 | 11.79 | 1,073 | 0.95762 | 1.601 | 13.57 |
| Pro auto | 1,526 | 0.95450 | 1.090 | 11.96 | 1,056 | 0.95875 | 1.584 | 13.04 |
| Pro SAH4-half | 1,290 | 0.96780 | 1.077 | 9.13 | 656 | 0.96347 | 2.108 | 9.89 |
| Glass | — | — | — | 24.66 | 1,282 | 0.95881 | 1.160 | 24.73 |
| Glass SQ4 | — | — | — | 6.91 | — | — | — | 6.86 |
| hnswlib | 1,103 | 0.95930 | 1.399 | 18.31 | 800 | 0.95754 | 1.921 | 18.35 |
| FAISS HNSW | 1,044 | 0.96090 | 1.495 | 26.54 | 746 | 0.95555 | 2.097 | 26.58 |

### GIST

| Configuration | k=10 QPS | Recall | p99 ms | Build s | k=100 QPS | Recall | p99 ms | Build s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OSS auto | 3,078 | 0.95350 | 0.385 | 58.24 | 1,110 | 0.95391 | 1.031 | 57.54 |
| Pro auto | 3,207 | 0.95300 | 0.367 | 56.36 | 1,169 | 0.95405 | 0.997 | 56.93 |
| Pro SAH4-half | 3,088 | 0.95340 | 0.371 | 28.62 | 1,560 | 0.95478 | 0.749 | 39.66 |
| Glass | 467 | 0.96660 | 2.736 | 223.10 | 458 | 0.95352 | 2.773 | 222.94 |
| Glass SQ4 | — | — | — | 64.13 | — | — | — | 63.85 |
| hnswlib | 282 | 0.95220 | 4.525 | 166.56 | 155 | 0.95562 | 8.267 | 166.59 |
| FAISS HNSW | 210 | 0.96850 | 6.037 | 218.62 | 146 | 0.96335 | 8.577 | 218.01 |

### GooAQ

| Configuration | k=10 QPS | Recall | p99 ms | Build s | k=100 QPS | Recall | p99 ms | Build s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OSS auto | 15,777 | 0.96160 | 0.105 | 124.22 | 4,475 | 0.95425 | 0.318 | 135.24 |
| Pro auto | 15,261 | 0.95380 | 0.114 | 123.69 | 4,370 | 0.95389 | 0.326 | 136.01 |
| Pro SAH4-half | 16,613 | 0.95500 | 0.099 | 72.18 | 4,854 | 0.96714 | 0.297 | 75.59 |
| Glass | 14,325 | 0.95460 | 0.115 | 217.30 | 2,865 | 0.96250 | 0.484 | 233.28 |
| Glass SQ4 | 16,320 | 0.96740 | 0.096 | 62.90 | 5,394 | 0.96435 | 0.261 | 67.51 |
| hnswlib | 4,685 | 0.95870 | 0.377 | 172.73 | 1,464 | 0.96497 | 1.010 | 178.86 |
| FAISS HNSW | 4,313 | 0.95180 | 0.499 | 251.60 | 1,753 | 0.96696 | 0.876 | 265.74 |

## How stable are the rankings?

- On GooAQ at k=10, Pro SAH4-half reached 16,613 QPS at 0.9550 recall and Glass SQ4 reached 16,320 at 0.9674. Pro SAH4-half was first in only one of three replicate groups. There is little evidence for choosing between these methods on speed alone.
- On GIST at k=10, Pro auto reached 3,207 QPS at 0.9530 and Glass reached 467 at 0.9666. The coarse sweep matters. In the first build Glass reached 0.9419 at width 400 and 0.9666 at width 800. An intermediate width could improve its reported throughput. The observed ratio cannot estimate a speedup at identical recall.
- Unequal recall can be bounded from the published CSV. On GIST at k=10, OSS auto still reached 1,678 QPS at 0.9828 recall. Glass reached 467 QPS at 0.9666 and FAISS HNSW 210 at 0.9685. Against those two, 3.6x and 8.0x are safer ratios than the 6.6x and 14.7x that the 0.95 table suggests. The hnswlib entry (282 QPS at 0.9522) is already close to OSS auto's 0.9535, so 10.9x compares nearly equal recall.
- Epzero could also use a planner-selected width. Restricting all methods to the common grid below preserved the highest median configuration in all six cells at 0.95. Pro auto on GIST at k=10 fell to 3,095 QPS. Pro SAH4-half on GIST at k=100 fell from 1,560 to 1,244. The two auto modes on COCO at k=10 differed by less than 1%.
- The same queries served for selection and reporting. Replicates measure rebuild variability on this CPU family. No inference about independent traffic, GPU performance, or an official leaderboard follows from these results.

## Method

We ran 18 matched tasks on exclusive Intel Xeon Gold 6226 nodes with Linux. Each dataset and depth had three builds per configuration. We rotated method order, used a fresh process per method, 24 construction threads and one search thread pinned after construction. The graph parameters were M=16 and construction width 200. Glass used R=32 and L=200. Its standard configuration used FP32 construction, SQ8U search and FP32 refinement. Glass SQ4 used SQ8U construction, SQ4U search and FP16 refinement. Epzero auto planned at the requested k. The explicit Pro configuration used SAH4 with half vectors. All searched by L2 distance, with normalized inputs for COCO and GooAQ. Recall is the fraction of supplied top-k IDs returned, averaged over queries.

The shared widths were 10, 12, 16, 20, 32, 40, 60, 80, 120, 200, 400, 800 and 1200 at k=10, and 100, 150, 200, 300, 400, 600, 800, 1200 and 1600 at k=100. Equal width does not imply equal work. We calculated median QPS across five timed batches at each setting and chose the fastest qualifying setting per build. The summary CSV retains missing cells at floors 0.90, 0.95, 0.98 and 0.99.

We used release source builds for OSS 1.3.0 and Pro 1.4.0, Glass 2.1.0 (commit `d2296ec447d2374ee8f88c6d3b85be1b1e434ad3`), hnswlib 0.8.0, faiss-cpu 1.16.1, NumPy 2.5.5 and h5py 3.16.0. The [paired protocol](https://github.com/Lazeeez/Epzero/tree/main/scripts/slurm/paired) describes the runner. Rebuilding both editions requires licensed Pro access. The public numerical check uses only Python 3.11+.

```sh
python scripts/slurm/tests/test_release_server.py
```

This recomputes all summaries and prints the shared-grid sensitivity at 0.95. Raw neighbour IDs were not collected for this timing campaign. The public check reproduces aggregation from reported recall and timings.

| Dataset | Vectors × dimensions | Input SHA-256 |
| --- | ---: | --- |
| COCO Nomic | 282,360 × 768 | `dd6391da4e010071832346e65ceb2e86adfd08ca83d7e0513d9ffac74e5e9131` |
| GIST | 1,000,000 × 960 | `8e95831936bfdbfa0a56086942e2cf98cd703517c67f985914183eb4cdbf026a` |
| GooAQ DistilRoBERTa | 1,475,024 × 768 | `96a19109ba8a7e77d681d480f600eaa36b8f0fb453bb98bb3e1915c8cc5f2df9` |

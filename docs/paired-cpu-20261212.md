# Paired CPU benchmark for OSS 1.2.2 and Pro 1.3.1

Maintainer-run PACE job 7687550. These measurements predate OSS 1.3.0 and Pro 1.4.0.

Single-thread search on a Xeon Gold 6226. Each of three independent index builds used 24 build threads. For each build we selected the fastest measured search effort reaching 95% recall and report median QPS across builds. The selected efforts can achieve different recall. External engines were FAISS HNSW, hnswlib, Glass, and Glass SQ4.

| Dataset | k | OSS auto | Pro auto | Pro SAH4-half | Fastest external |
| --- | --- | --- | --- | --- | --- |
| GIST | 10 | 3,099 | 3,165 | 3,091 | 354 · Glass |
| GIST | 100 | 1,075 | 1,164 | 1,559 | 455 · Glass |
| GooAQ | 10 | 15,258 | 15,425 | 16,680 | 16,745 · Glass SQ4 |
| GooAQ | 100 | 4,299 | 4,369 | 4,826 | 5,580 · Glass SQ4 |
| COCO | 10 | 1,524 | 1,530 | 1,273 | 1,104 · hnswlib |
| COCO | 100 | 1,075 | 1,063 | 651 | 1,279 · Glass |

At k=100 on GIST, SAH4-half reduced p99 from 0.998 ms with Pro auto to 0.749 ms. On COCO at the same depth it raised p99 from 1.565 to 2.116 ms. Start with auto and check the explicit preset on representative queries at your required recall.

[Attained recall, throughput, p99 and build time at every floor](../web/public/benchmarks/pace-7687550-operating-points.csv) · [Individual build throughput](../web/public/benchmarks/pace-7687550-paired-summary.csv)

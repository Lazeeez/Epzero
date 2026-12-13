# Release comparison

[Documentation](README.md) · [Quickstart](quickstart.md) · [Known limitations](limitations.md)

## Start with the server comparison

The [Xeon Gold 6226 results](server-cpu-20261213.md) cover COCO, GIST and GooAQ at two search depths. Choose a recall floor and compare qualified methods. Keep the pilot below separate because the hardware and dataset differ.

## Fashion-MNIST pilot

We measured OSS 1.3.0 and Pro 1.4.0 alongside Glass, hnswlib and FAISS on Fashion-MNIST. We used **a private system** with 60,000 vectors, 1,000 queries and one search thread. Each entry is the median across three builds at the fastest measured setting per build reaching at least 0.95 recall.

| Configuration | QPS at k=10 | Recall | Build (s) | QPS at k=100 | Recall | Build (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OSS auto | 23,969 | 0.9523 | 5.27 | 6,834 | 0.9518 | 5.45 |
| Pro auto | 23,628 | 0.9524 | 5.31 | 6,967 | 0.9518 | 5.29 |
| Pro SAH4-half | 44,950 | 0.9552 | 4.04 | 11,045 | 0.9519 | 4.08 |
| Glass | 48,532 | 0.9511 | 9.20 | 9,034 | 0.9938 | 9.52 |
| Glass SQ4 | 53,711 | 0.9517 | 3.94 | 10,553 | 0.9937 | 4.09 |
| hnswlib | 15,266 | 0.9505 | 7.20 | 3,773 | 0.9937 | 6.98 |
| FAISS HNSW | 17,215 | 0.9689 | 7.46 | 4,374 | 0.9932 | 7.48 |

At k=100 the competing libraries reached about 0.99 recall and the Epzero configurations about 0.95. These throughputs correspond to different operating points. A stricter requirement can change which methods qualify.

[Full sweep and reproduction details](fashion-cpu-20261212.md) · [Explore four recall floors](https://epzero.dev/benchmarks) · [Evidence policy](../BENCHMARKS.md)

# Local CPU pilot for OSS 1.3.0 and Pro 1.4.0

[Documentation](README.md) · [Quickstart](quickstart.md) · [Known limitations](limitations.md)

Maintainer measurements from 12 December 2026 on Fashion-MNIST. Each throughput is the median across three fresh builds at the fastest measured setting reaching 95% recall in each build. The recall and build seconds columns are medians across the same builds. QPS measures batch throughput with one search thread.

| Configuration | QPS at k=10 | Recall | Build (s) | QPS at k=100 | Recall | Build (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OSS auto | 23,969 | 0.9523 | 5.27 | 6,834 | 0.9518 | 5.45 |
| Pro auto | 23,628 | 0.9524 | 5.31 | 6,967 | 0.9518 | 5.29 |
| Pro SAH4-half | 44,950 | 0.9552 | 4.04 | 11,045 | 0.9519 | 4.08 |
| Glass | 48,532 | 0.9511 | 9.20 | 9,034 | 0.9938 | 9.52 |
| Glass SQ4 | 53,711 | 0.9517 | 3.94 | 10,553 | 0.9937 | 4.09 |
| hnswlib | 15,266 | 0.9505 | 7.20 | 3,773 | 0.9937 | 6.98 |
| FAISS HNSW | 17,215 | 0.9689 | 7.46 | 4,374 | 0.9932 | 7.48 |

[All timed samples and measured search efforts](../web/public/benchmarks/fashion-130-140-sweeps.csv) · [All recall floors and per-build throughput](../web/public/benchmarks/fashion-130-140-summary.csv)

## How to interpret this pilot

From the repository root, run `python scripts/slurm/tests/test_release_pilot.py` to recompute
all 56 summary rows from the timed samples using only the Python standard library.

- The recall floor is a minimum. At k=100 the external libraries start near 99% recall, while several Epzero settings reach roughly 95%. Compare the full curves before choosing an engine. A difference at this floor does not estimate speed at equal recall.
- Selecting settings on the measured queries estimates the best observed performance in this sweep. Validate a chosen setting on separate application traffic. The three builds share a private system, operating system and query prefix. Scheduling and temperature can affect throughput.
- Start with auto. Measure the explicit Pro preset on representative data, particularly when the depth or embedding distribution changes. The pilot covers one small Euclidean dataset. The separate [Slurm protocol](../scripts/slurm/paired/README.md) uses larger datasets, different build resources and source builds.

## Protocol and provenance

The input was the first 1,000 test queries against 60,000 784-dimensional base vectors from `fashion-mnist-784-euclidean.hdf5`. We used the supplied neighbor labels. Each configuration ran in a fresh process with four build threads and one search thread on a Core i5-13420H under WSL2. The driver rotated method order between rebuilds. Each setting used three timed batches after recall measurement. The separately timed latency sample covers only the first 100 queries, making p99 exploratory. Missing throughput in the summary indicates fewer than three qualifying builds.

The Linux CPython 3.12 wheels ran alongside NumPy 2.5.5, h5py 3.16.0, Glass 2.1.0, hnswlib 0.8.0 and faiss-cpu 1.16.1. Glass was built from commit `d2296ec447d2374ee8f88c6d3b85be1b1e434ad3`. The paired runner used `--pilot --threads 4` at k=10 and k=100 with replicate IDs 0, 1 and 2. Repeating the full paired run requires Pro access. The two CSVs permit recalculation without installing Pro.

| Input | SHA-256 |
| --- | --- |
| Data | `7f24e5122b71346346686a6ea80e08d9145b9c020f9f2db4c4c799dfcfc96a07` |
| OSS wheel | `687b3e2e372619adb26fc2a05fabb0f3f079fd0b071de15a919eebd0d023942e` |
| Pro wheel | `8d2cfb525a6210669510d98602b25be8b02e9b0d463dc05869df03cc99470a06` |
| Driver | `1077a93b3a51f42f84a9b1cc9603f940698428ff8110871c1a45c4e4716ee7d0` |
| Comparison harness | `f1acbd86a02b2430c751b977839b548789867fca1e5e48656adf6ee79e794f5a` |

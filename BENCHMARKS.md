# Benchmarking OSS 1.3.0 and Pro 1.4.0

[Xeon Gold 6226 data and method](docs/server-cpu-20261213.md) · [Private system pilot](docs/fashion-cpu-20261212.md) · [Interpretation](docs/performance.md) · [Interactive comparison](https://epzero.dev/benchmarks)

## Read the comparison

1. Pick a dataset close to your workload and choose how many results you need (`k`).
2. Set a minimum recall. A missing entry means the method did not qualify on all three builds. It does not mean zero throughput.
3. Compare queries per second (QPS) within that dataset, depth and recall floor. Check the achieved recall and variation across builds. Batch throughput alone cannot tell you the latency of a single request.

These are maintainer measurements. We selected settings on the measured queries, so use fresh queries for deployment decisions. Keep the two studies separate.

| Study | Raw settings | Aggregates | What the check verifies |
| --- | --- | --- | --- |
| [Xeon Gold 6226](docs/server-cpu-20261213.md) | [1,432 settings](web/public/benchmarks/server-130-140-sweeps.csv) | [168 summaries](web/public/benchmarks/server-130-140-summary.csv) | Qualification across builds and sensitivity to the search-width grid |
| [Fashion-MNIST pilot](docs/fashion-cpu-20261212.md) | [327 settings](web/public/benchmarks/fashion-130-140-sweeps.csv) | [56 summaries](web/public/benchmarks/fashion-130-140-summary.csv) | Batch medians and the fastest qualifying setting per build |

## Recompute the public comparison

Run both checks from the repository root with Python 3.11 or later. The CSV files are included. Verification needs neither the original datasets nor a licensed wheel.

```sh
python scripts/slurm/tests/test_release_server.py
python scripts/slurm/tests/test_release_pilot.py
```

Both commands should exit successfully. They check arithmetic and selection rules on recorded measurements. A new timing run requires the hardware, datasets and software described in the study.

## Rerun and extend

- Use isolated environments. Install `epzero==1.3.0` for OSS. Install the licensed `epzero-pro` 1.4.0 wheel in another environment. Check both distribution metadata and `epzero.__version__`. Avoid importing a checkout by accident.
- Follow the [paired runner instructions](https://github.com/Lazeeez/Epzero/tree/main/scripts/slurm/paired) for the private two-edition packet and validation. Keep private wheels and source out of public uploads. For Glass use the commit and build recipe in the runner and the pilot methods.
- The [VIBE adapter](https://github.com/Lazeeez/Epzero/tree/main/vibe) targets OSS only. A submitted adapter does not establish an independent ranking.
- For additional experiments publish input hashes, hardware, exact settings, all seeds, timed samples, failed cells and a selection rule. Keep smoke tests, CI regression bounds and browser measurements separate from release results.

The server campaign passed intake for all 18 benchmark tasks. Results apply to the tested CPU and workloads.

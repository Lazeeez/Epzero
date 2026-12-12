# Benchmarking OSS 1.3.0 and Pro 1.4.0

[Measurements, hashes and machine details](docs/fashion-cpu-20261212.md) · [Interpretation](docs/performance.md) · [Interactive comparison](https://epzero.dev/benchmarks)

## Recompute the public comparison

From the repository root with Python 3.11 or later, run the following command.

```sh
python scripts/pace/tests/test_release_pilot.py
```

It recomputes the medians of three timed batches, chooses the fastest setting reaching each floor per build and checks all 56 aggregate rows against 327 measured settings. A summary is eligible only if all three builds qualified. The complete timing CSV includes slower configurations and failed recall targets.

## Rerun and extend

- Use isolated environments. Install `epzero==1.3.0` for OSS. Install the licensed `epzero-pro` 1.4.0 wheel in another environment. Check both distribution metadata and `epzero.__version__`. Avoid importing a checkout by accident.
- Follow the [paired runner instructions](https://github.com/Lazeeez/Epzero/tree/main/scripts/pace/paired) for the private two-edition packet and validation. Keep private wheels and source out of public uploads. For Glass use the commit and build recipe in the runner and the pilot methods.
- The [VIBE adapter](https://github.com/Lazeeez/Epzero/tree/main/vibe) targets OSS only. A submitted adapter does not establish an independent ranking.
- For additional experiments publish input hashes, hardware, exact settings, all seeds, timed samples, failed cells and a selection rule. Keep smoke tests, CI regression bounds and browser measurements separate from release results.

Server results require a successful intake of the complete release-pinned campaign. This page makes no server, GPU or cross-platform performance claim.

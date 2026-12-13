# Measuring search performance

[Documentation](README.md) · [Quickstart](quickstart.md) · [Known limitations](limitations.md)

See [Xeon Gold 6226 results](server-cpu-20261213.md) and the [Fashion-MNIST pilot on a private system](fashion-cpu-20261212.md) for OSS 1.3.0 and Pro 1.4.0. [Explore the results](https://epzero.dev/benchmarks) or download the CSV files from the methods page.

## Selecting an operating point

1. Choose k and a minimum acceptable recall. Generate ground truth with the same metric, labels and filters. Document ties and normalization.
2. Tune each method on a calibration split. Freeze the settings before evaluating on independent queries. For an exploratory sweep, label the selection explicitly and publish every setting.
3. Run fresh builds with rotating method order. Report achieved recall, build time, batch throughput and latency separately. If a method misses the floor, leave its throughput at that floor empty.
4. Measure service concurrency, tail latency, steady-state memory and maintenance under the intended update rate. Single-thread batch throughput alone cannot predict these outcomes.

## Scope

The two editions share an import name and need separate environments. Record the installed distribution, runtime version and wheel digest. Keep results from different datasets, hardware and search depths separate. No GPU, server or third-party leaderboard ranking follows from the local pilot.

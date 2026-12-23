# Paired CPU retrieval benchmark

[Release tables and local verification](../../../BENCHMARKS.md) · [Validate a result](#validating-returned-results) · [Prepare a run](#preparing-a-run)

To verify the published tables, follow the release guide above. The complete paired run requires private Pro access. For public OSS runner verification,
see the [VIBE adapter](../../../vibe/README.md).

## Validating returned results

Keep the original private packet. Copy the entire results directory into a fresh location
under `build/`. From this repository, run the following with Python 3.11 or newer.

```bash
python scripts/slurm/paired/intake.py build/returned/results build/paired-oss130-pro140.tar.gz build/verified-pair
```

This checks the 18 task IDs, method order, driver and harness hashes, CPU, versions,
dataset consistency and raw sweeps. It recreates every selected operating point and
writes two CSV files and the original packet digest. Build time covers all three builds
even when a method misses a recall floor. A checksum establishes consistency with the
packet. Independent reproduction requires a separate run.

## Preparing a run

From the OSS checkout, run `python scripts/slurm/paired/pack.py --pro ../Epzero-Pro` with Python 3.11 or later. The resulting `build/paired-oss130-pro140.tar.gz` contains proprietary Pro source. Transfer it to a private directory on cluster scratch. The packer reads both native builds and the Pro comparison harness from pinned Git commits for OSS 1.3.0 and Pro 1.4.0. Each edition is installed under a separate import path.

Before submitting, check the partition names and CPU constraint in `run.sbatch` against your Slurm configuration. The benchmark checkout must provide `.slurm-bench/bin/python` and the build tools under `.slurm-tools/bin/`. If you already have a configured checkout, link those names to the existing environment and tools there. Keep the original packet for validating earlier runs.

In the unpacked directory on the login node, run:

```bash
umask 077
tar -xzf paired-oss130-pro140.tar.gz
export BENCH_ROOT=/path/to/the/existing/Epzero/benchmark-checkout
bash prepare.sh
```

Preparation uses the Python environment, build tools and competitor source caches from the previous CPU runs. It stages build wheels and datasets before submitting. Allow approximately 10 GB on scratch for dataset downloads if GIST, GooAQ and COCO are missing from the existing cache. The smoke job must succeed before the 18-task array can start. Submission receipts are in `results/smoke.job` and `results/full.job`. Each array task builds all seven configurations from scratch on one exclusive Gold 6226 node. The task mapping is `6 * replicate + 2 * dataset_index + depth_index`, in the order GIST, GooAQ, COCO and depths 10, 100.

Each method builds in its own process with 24 build threads and a single search thread. Epzero auto is calibrated at the requested k on both editions. Pro also runs an explicit 4-bit preset with half-precision reranking. All seven methods receive the same base vectors and held-out queries. The Epzero presets receive no sample queries from the VIBE learn split. The common harness normalizes cosine-like data before L2 search. Each cell records the dataset digest, engine source archives, compiler and CPU information, search effort, measured recall, five individual throughput measurements and p50/p95/p99 on 500 individual queries. The throughput sweep also includes Epzero's calibrated effort. The job rotates method order between rebuilds. Builds on a given dataset share its fixed query set.

After completion, from the unpacked directory run:

```bash
"$BENCH_ROOT/.slurm-bench/bin/python" report.py results > paired-summary.csv
```

The report validates checksums and requires all 18 distinct cells. At each recall floor it selects each method's fastest qualifying measured point within each build and reports all three values. The aggregate median requires three qualifying builds. A blank QPS means the sweep did not reach that floor. For a consumer-facing comparison, inspect the actual recall and search effort along with QPS. Selecting a point after seeing the test set estimates an empirical performance envelope. The harness's RSS delta includes allocator and build effects and does not measure peak or steady-state index memory. These runs exercise static CPU retrieval under the project's harness.

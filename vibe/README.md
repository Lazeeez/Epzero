# Epzero in VIBE

[VIBE](https://github.com/vector-index-bench/vibe) benchmarks vector search on modern embeddings,
including out-of-distribution queries (text searching images, for example). `epzero/` is Epzero's entry
in its format: the adapter (`module.py`), the parameter grid (`config.yml`) and the container
(`image.def`, pinned to a released version).

The adapter pins OSS 1.3.1 and builds each index with `epzero.build`. Small datasets below
1,000 rows use full precision. For larger datasets, check the recorded `epzero_plan` for the
chosen representation. VIBE sweeps the search beam width. For out-of-distribution datasets,
`fit_ood` samples up to 1,000 learning queries with a fixed seed and enables `check_walk` when
samples are available. Builds and searches use one thread.

The [release measurements](../BENCHMARKS.md) use the earlier OSS 1.3.0 wheel. Keep new 1.3.1 runs separate when reporting results.

## Running it

From the Epzero repository root, use a shell with Git and the [upstream runner prerequisites](https://github.com/vector-index-bench/vibe). Start with an empty destination for the VIBE clone.

```bash
epzero_root="$PWD"
git clone https://github.com/vector-index-bench/vibe.git ../vibe-runner
cd ../vibe-runner
cp -r "$epzero_root/vibe/epzero" vibe/algorithms/epzero
./install.sh --algorithm epzero
python3 run.py --dataset laion-clip-512-normalized --algorithm epzero
./export_results.sh && ./plot.sh --dataset laion-clip-512-normalized
```

Track the [upstream submission](https://github.com/vector-index-bench/vibe/pull/24).
Runner compatibility tests do not establish an independent performance ranking.

## On a Slurm cluster

Return to the Epzero root. Review the resources and paths in each batch script for your cluster before submission.

VIBE itself, with its containers, on dedicated Gold 6226 nodes (Cascade Lake, the CPU family of
VIBE's published results), against hnswlib, Glass, SymphonyQG and the RaBitQ methods, SVS (Vamana,
LVQ, LeanVec), NGT, LoRANN and ScaNN:

```bash
bash scripts/slurm/vibe-env.sh                 # once, on a login node: VIBE at a pinned commit + this entry
sbatch scripts/slurm/vibe-images.sbatch        # once: builds the images (fails in minutes if it can't)
sbatch --export=ALL,DATASET=agnews-mxbai-1024-euclidean scripts/slurm/vibe.sbatch
sbatch --export=ALL,DATASET=imagenet-clip-512-normalized scripts/slurm/vibe.sbatch
sbatch --export=ALL,DATASET=laion-clip-512-normalized scripts/slurm/vibe.sbatch
```

Each dataset job writes VIBE's summary tables to `slurm-results/vibe/<dataset>-<job>/`. For quicker
iteration against Glass alone, `bench/compete.py` (rounds 8 and 9) runs the same datasets without
containers.

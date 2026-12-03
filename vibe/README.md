# Epzero in VIBE

[VIBE](https://github.com/vector-index-bench/vibe) benchmarks vector search on modern embeddings,
including out-of-distribution queries (text searching images, for example). `epzero/` is Epzero's entry
in its format: the adapter (`module.py`), the parameter grid (`config.yml`) and the container
(`image.def`, pinned to a released version).

The adapter builds each index with `epzero.build`, so Epzero configures itself for each dataset, and
VIBE sweeps the beam width. On out-of-distribution datasets VIBE passes sample queries (`fit_ood`), and
Epzero calibrates its search on them and runs `check_walk=True` so cross-modal query shift (e.g. text
searching images) automatically drops principal-direction traversal when full-dimension 8-bit codes are
faster or more accurate. `query()` passes contiguous float32 vectors directly without per-query slicing
or mask-copy overhead. Builds and queries use one thread, as VIBE requires.

## Running it

```bash
git clone https://github.com/vector-index-bench/vibe.git && cd vibe
cp -r ../Epzero/vibe/epzero vibe/algorithms/epzero
./install.sh --algorithm epzero
python3 run.py --dataset laion-clip-512-normalized --algorithm epzero
./export_results.sh && ./plot.sh --dataset laion-clip-512-normalized
```

To submit, open a pull request adding `vibe/algorithms/epzero/` and a row in VIBE's algorithm table
with the pinned version.

## On PACE

VIBE itself, with its containers, on dedicated Gold 6226 nodes (Cascade Lake, the CPU family of
VIBE's published results), against hnswlib, Glass, SymphonyQG and the RaBitQ methods, SVS (Vamana,
LVQ, LeanVec), NGT, LoRANN and ScaNN:

```bash
bash scripts/pace/vibe-env.sh                 # once, on a login node: VIBE at a pinned commit + this entry
sbatch scripts/pace/vibe-images.sbatch        # once: builds the images (fails in minutes if it can't)
sbatch --export=ALL,DATASET=agnews-mxbai-1024-euclidean scripts/pace/vibe.sbatch
sbatch --export=ALL,DATASET=imagenet-clip-512-normalized scripts/pace/vibe.sbatch
sbatch --export=ALL,DATASET=laion-clip-512-normalized scripts/pace/vibe.sbatch
```

Each dataset job writes VIBE's summary tables to `pace-results/vibe/<dataset>-<job>/`. For quicker
iteration against Glass alone, `bench/compete.py` (rounds 8 and 9) runs the same datasets without
containers.

#!/usr/bin/env bash
# Runs VIBE Apptainer/Singularity validation for epzero==1.0.0 on Gold 6226 nodes.
#
# By default (BUILD_LOCAL=1), EVERY container image (.sif), dataset (.hdf5), and raw result lives
# exclusively on the compute node's 1 TB $SLURM_TMPDIR/$TMPDIR and is deleted on exit — scratch
# only receives the small exported summary.parquet, *__detail.parquet, and logs (<10 MB per job).
#
# Run once on a login node before submitting (tiny ~3 MB VIBE git clone only):
#   bash scripts/pace/vibe-env.sh
#
# Submit:
#   bash scripts/pace/vibe-1.0.sh                                    # zero-scratch node-local builds
#   METHODS="epzero hnswlib glass" bash scripts/pace/vibe-1.0.sh     # faster subset (~20 min image build)
#   RUN_K10=1 bash scripts/pace/vibe-1.0.sh                          # also queue separate k=10 runs
#   BUILD_LOCAL=0 bash scripts/pace/vibe-1.0.sh                      # build shared .sif on scratch once
set -euo pipefail

DATASETS="${DATASETS:-agnews-mxbai-1024-euclidean imagenet-clip-512-normalized laion-clip-512-normalized}"
BUILD_LOCAL="${BUILD_LOCAL:-1}"

dep=""
if [ "$BUILD_LOCAL" = "0" ] && [ -z "${SKIP_IMAGES:-}" ]; then
  img_job=$(sbatch --parsable --export=ALL scripts/pace/vibe-images.sbatch)
  echo "$img_job  vibe-images (epzero==1.0.0 + ${METHODS:-default methods}, stored on scratch)"
  dep="--dependency=afterok:$img_job"
fi

for dataset in $DATASETS; do
  if [ "$BUILD_LOCAL" = "1" ]; then
    job=$(env DATASET="$dataset" COUNT=100 BUILD_LOCAL=1 sbatch --parsable --export=ALL scripts/pace/vibe.sbatch)
    echo "$job  vibe $dataset k=100 (node-local TMPDIR, zero scratch images)"
    if [ -n "${RUN_K10:-}" ]; then
      job10=$(env DATASET="$dataset" COUNT=10 BUILD_LOCAL=1 sbatch --parsable --export=ALL scripts/pace/vibe.sbatch)
      echo "$job10  vibe $dataset k=10 (node-local TMPDIR, zero scratch images)"
    fi
  else
    job=$(env DATASET="$dataset" COUNT=100 sbatch --parsable --export=ALL $dep scripts/pace/vibe.sbatch)
    echo "$job  vibe $dataset k=100"
    if [ -n "${RUN_K10:-}" ]; then
      job10=$(env DATASET="$dataset" COUNT=10 sbatch --parsable --export=ALL $dep scripts/pace/vibe.sbatch)
      echo "$job10  vibe $dataset k=10"
    fi
  fi
done

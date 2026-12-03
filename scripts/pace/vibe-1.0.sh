#!/usr/bin/env bash
# Builds VIBE Apptainer/Singularity images for epzero==1.0.0 and competitors, then queues the
# initial public VIBE validation datasets (AGNews, ImageNet-CLIP, LAION-CLIP) on Gold 6226 nodes.
#
# Run once on a login node before submitting:
#   bash scripts/pace/vibe-env.sh
#
# Then submit:
#   bash scripts/pace/vibe-1.0.sh
#   RUN_K10=1 bash scripts/pace/vibe-1.0.sh             # also queue separate k=10 runs
#   METHODS="epzero hnswlib glass" bash scripts/pace/vibe-1.0.sh   # fast subset
#   SKIP_IMAGES=1 bash scripts/pace/vibe-1.0.sh         # reuse already-built .sif images
set -euo pipefail

DATASETS="${DATASETS:-agnews-mxbai-1024-euclidean imagenet-clip-512-normalized laion-clip-512-normalized}"

dep=""
if [ -z "${SKIP_IMAGES:-}" ]; then
  img_job=$(sbatch --parsable --export=ALL scripts/pace/vibe-images.sbatch)
  echo "$img_job  vibe-images (epzero==1.0.0 + ${METHODS:-default methods})"
  dep="--dependency=afterok:$img_job"
fi

for dataset in $DATASETS; do
  job=$(env DATASET="$dataset" COUNT=100 sbatch --parsable --export=ALL $dep scripts/pace/vibe.sbatch)
  echo "$job  vibe $dataset k=100"
  if [ -n "${RUN_K10:-}" ]; then
    job10=$(env DATASET="$dataset" COUNT=10 sbatch --parsable --export=ALL $dep scripts/pace/vibe.sbatch)
    echo "$job10  vibe $dataset k=10"
  fi
done

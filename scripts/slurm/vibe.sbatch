#!/usr/bin/env bash
# Runs VIBE (vector-index-bench) on one of its datasets with the methods built by vibe-images.sbatch,
# on a dedicated Gold 6226 node, as VIBE itself runs: one core per index, k = 100 by default, every
# method's own parameter grid. Then exports VIBE's summary tables.
#   sbatch --export=ALL,DATASET=agnews-mxbai-1024-euclidean scripts/slurm/vibe.sbatch
#   sbatch --export=ALL,DATASET=imagenet-clip-512-normalized scripts/slurm/vibe.sbatch
#   sbatch --export=ALL,DATASET=laion-clip-512-normalized scripts/slurm/vibe.sbatch
# Options: COUNT=10 for k = 10; PARALLELISM=n indexes benchmarked at once (default 12 of the node's 24
# cores, which leaves memory bandwidth spare); METHODS="a b" to run fewer of the built methods.
# EXPORT_FROM=<folder> skips the run and exports a results folder saved from an earlier job instead (one that
# would have timed out: VIBE keeps its results on the node's disk until the export, so copy them off first):
#   sbatch --time=02:00:00 --export=ALL,DATASET=glove-200-cosine,EXPORT_FROM=$PWD/<saved results> scripts/slurm/vibe.sbatch
#
# The dataset (2-5 GB) is downloaded to the node's own disk and VIBE runs there. Result:
# slurm-results/vibe/<dataset>-<job>/ (untracked; copy it back with scp): VIBE's summary.parquet and
# <dataset>__detail.parquet, the run log and the node's description.
#SBATCH --job-name=epzero-vibe
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --constraint=gold6226
#SBATCH --partition=coc-cpu,ice-cpu   # the partitions with Gold 6226 nodes
#SBATCH --mem=0
#SBATCH --tmp=100G
#SBATCH --time=16:00:00
#SBATCH --output=vibe-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/slurm/vibe-lib.sh
: "${DATASET:?pass the dataset: sbatch --export=ALL,DATASET=agnews-mxbai-1024-euclidean ...}"
COUNT="${COUNT:-100}"
PARALLELISM="${PARALLELISM:-12}"
vibe_runtime
vibe_local
trap 'rm -rf "${VIBE_LOCAL:?}"' EXIT
export APPTAINER_TMPDIR="$VIBE_LOCAL/tmp" APPTAINER_CACHEDIR="$VIBE_LOCAL/cache"
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"

WORK="$VIBE_LOCAL/vibe"
mkdir -p "$WORK/images" "$WORK/data"
(cd "$VIBE_DIR" && tar --exclude=./images --exclude=./results --exclude=./data --exclude=./.git -cf - .) | (cd "$WORK" && tar -xf -)

if [ -n "${BUILD_LOCAL:-}" ]; then
  # Zero .sif images on scratch: build all requested images + plot.sif on the compute node's local disk.
  printf 'Bootstrap: docker\nFrom: ubuntu:24.04\n\n%%post\n  true\n' > "$VIBE_LOCAL/probe.def"
  if singularity build -F "$VIBE_LOCAL/probe.sif" "$VIBE_LOCAL/probe.def"; then
    export VIBE_FAKEROOT=""
  elif VIBE_FAKEROOT=1 singularity build -F "$VIBE_LOCAL/probe.sif" "$VIBE_LOCAL/probe.def"; then
    export VIBE_FAKEROOT=1
  else
    echo "This node can't build container images, plain or with --fakeroot." >&2
    exit 1
  fi
  rm -f "$VIBE_LOCAL/probe.sif" "$VIBE_LOCAL/probe.def"
  (
    cd "$WORK"
    for method in $VIBE_METHODS; do
      echo "== build $method (node-local)"
      ./install.sh --algorithm "$method" --build-dir "$VIBE_LOCAL/build" --image-dir "$WORK/images" --force
    done
    echo "== build plot.sif (node-local)"
    singularity build -F "$WORK/plot.sif" plot.def   # bootstraps from images/base.sif, so that goes only after
    rm -f "$WORK/images/base.sif"                    # keep only method images where VIBE looks for methods
  )
  IMG_DIR="$WORK/images"
else
  VIBE_FAKEROOT="$(cat "$EPZERO_ROOT/.vibe/fakeroot" 2>/dev/null || true)"
  export VIBE_FAKEROOT
  for method in $VIBE_METHODS; do
    [ -f "$VIBE_DIR/images/$method.sif" ] || { echo "no image for $method: run scripts/slurm/vibe-images.sbatch first (or pass BUILD_LOCAL=1)"; exit 1; }
    ln -s "$VIBE_DIR/images/$method.sif" "$WORK/images/$method.sif"
  done
  [ -f "$VIBE_DIR/plot.sif" ] || { echo "no plot.sif: run scripts/slurm/vibe-images.sbatch first (or pass BUILD_LOCAL=1)"; exit 1; }
  ln -sf "$VIBE_DIR/plot.sif" "$WORK/plot.sif"
  IMG_DIR="$VIBE_DIR/images"
fi
python3 -c "from ctypes.util import find_library as f; assert f('numa'), 'libnuma missing'"

OUT="$EPZERO_ROOT/slurm-results/vibe/$DATASET-$SLURM_JOB_ID"
mkdir -p "$OUT"
{
  date -u; hostname; lscpu; free -g
  singularity --version
  git -C "$VIBE_DIR" rev-parse HEAD
  singularity exec "$IMG_DIR/epzero.sif" python3 -c "import epzero; print('epzero', epzero.__version__)"
  singularity exec "$IMG_DIR/epzero.sif" cat /opt/epzero-commit 2>/dev/null || echo "epzero: the PyPI release"
  echo "methods: $VIBE_METHODS; count $COUNT; parallelism $PARALLELISM; build_local=${BUILD_LOCAL:-0}"
} > "$OUT/node.txt" 2>&1

echo "== download $DATASET"
curl -fsSL --retry 3 -o "$WORK/data/$DATASET.hdf5.part" \
  "https://huggingface.co/datasets/vector-index-bench/vibe/resolve/main/$DATASET.hdf5"
mv "$WORK/data/$DATASET.hdf5.part" "$WORK/data/$DATASET.hdf5"
ls -la "$WORK/data"

cd "$WORK"
if [ -n "${EXPORT_FROM:-}" ]; then
  echo "== export only, from $EXPORT_FROM"
  mkdir -p results && cp -r "$EXPORT_FROM/." results/
  echo "exported from $EXPORT_FROM (no run)" > "$OUT/run.log"
else
  echo "== run"
  python3 run.py --dataset "$DATASET" --count "$COUNT" --parallelism "$PARALLELISM" --image-dir images \
    2>&1 | tee "$OUT/run.log"
fi
echo "== export"
./export_results.sh --parallelism 8 --output export --skip-pca-mahalanobis 2>&1 | tail -20 | tee "$OUT/export.log"
cp export/summary.parquet export/*__detail.parquet "$OUT/"
ls -la "$OUT"
echo "PASS: VIBE $DATASET: $OUT"

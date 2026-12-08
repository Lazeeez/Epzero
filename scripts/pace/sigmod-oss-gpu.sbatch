#!/usr/bin/env bash
# Epzero OSS 1.2.1 CUDA GPU HNSW (FP16 vs SQ8 vs SQ8 + on-GPU FP16 exact rerank) benchmark on PACE.
# Builds Epzero with -DEPZERO_BUILD_CUDA=ON in node-local TMPDIR so the CPU .pace-bench venv stays untouched.
#
# Submit (override --gres=gpu:<NVIDIA_TYPE>:1 if needed; check `sinfo -p ice-gpu -o "%D %G"`):
#   sbatch scripts/pace/sigmod-oss-gpu.sbatch
#   sbatch --gres=gpu:H100:1 scripts/pace/sigmod-oss-gpu.sbatch
#   sbatch --export=ALL,DATASET=agnews-mxbai-1024-euclidean,VIBE=1 scripts/pace/sigmod-oss-gpu.sbatch
#SBATCH --job-name=epzero-gpu-oss
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:L40S:1
#SBATCH --mem=64G
#SBATCH --partition=ice-gpu
#SBATCH --time=02:00:00
#SBATCH --output=sigmod-oss-gpu-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/pace/env.sh
module load cuda 2>/dev/null || true

VENV="$EPZERO_ROOT/.pace-bench"
[ -x "$VENV/bin/python" ] || { echo "Run first on login node: bash scripts/pace/bench-env.sh"; exit 1; }

LOCAL_ROOT="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
WORKDIR="${LOCAL_ROOT:?}/epzero-gpu-${SLURM_JOB_ID:?}"
mkdir -p "$WORKDIR/stage" "$WORKDIR/engine-src"
trap 'rm -rf "${WORKDIR:?}"' EXIT

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | tr ' /' '__')
OUT="$EPZERO_ROOT/pace-results/gpu-$GPU_NAME/sigmod-oss-1.2.1"
mkdir -p "$OUT"
nvidia-smi > "$OUT/nvidia-smi.txt" 2>/dev/null || true

echo "== Building Epzero OSS 1.2.1 with CUDA enabled on $GPU_NAME"
cp -a "$EPZERO_ROOT/engine/CMakeLists.txt" "$EPZERO_ROOT/engine/pyproject.toml" \
      "$EPZERO_ROOT/engine/LICENSE" "$EPZERO_ROOT/engine/src" \
      "$EPZERO_ROOT/engine/include" "$EPZERO_ROOT/engine/python" \
      "$EPZERO_ROOT/engine/tools" "$WORKDIR/engine-src/"
CMAKE_ARGS="-DEPZERO_BUILD_CUDA=ON -DEPZERO_BUILD_TESTS=OFF -DEPZERO_BUILD_BENCH=OFF -DEPZERO_BUILD_NODE=OFF" \
  "$VENV/bin/pip" install --quiet --no-deps --upgrade --target "$WORKDIR/stage" "$WORKDIR/engine-src"
rm -rf "$WORKDIR/engine-src"

DATASET_ARG="synthetic"
if [ -n "${DATASET:-}" ]; then
  if [ -n "${VIBE:-}" ]; then
    DATA="$WORKDIR/$DATASET.hdf5"
    curl -fsSL --retry 3 -o "$DATA.part" "https://huggingface.co/datasets/vector-index-bench/vibe/resolve/main/$DATASET.hdf5"
    mv "$DATA.part" "$DATA"
    DATASET_ARG="$DATA"
  elif [ -f "data/ann/$DATASET.hdf5" ]; then
    DATASET_ARG="data/ann/$DATASET.hdf5"
  else
    DATA="$WORKDIR/$DATASET.hdf5"
    curl -fsSL --retry 3 -o "$DATA.part" "https://ann-benchmarks.com/$DATASET.hdf5"
    mv "$DATA.part" "$DATA"
    DATASET_ARG="$DATA"
  fi
fi

echo "== Running GPU HNSW ablation suite on $GPU_NAME"
PYTHONPATH="$WORKDIR/stage" "$VENV/bin/python" bench/sigmod_harness.py run \
  --suite gpu_hnsw \
  --dataset "$DATASET_ARG" \
  --n "${N:-100000}" \
  --dim "${DIM:-768}" \
  --queries "${QUERIES:-500}" \
  --k "${K:-10}" \
  --threads 8 \
  --out "$OUT"

PYTHONPATH="$WORKDIR/stage" "$VENV/bin/python" bench/sigmod_harness.py report --in "$OUT" --out "$OUT/tables"
echo "== Done: $OUT"

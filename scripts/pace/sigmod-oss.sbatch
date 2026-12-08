#!/usr/bin/env bash
# Epzero OSS 1.2.1 SIGMOD CPU ablation & systems benchmark suite on PACE.
# Runs bench/sigmod_harness.py (arrival_bias, presets, shift_fallback, group_commit) on an
# exclusive CPU node and exports JSON + CSV + LaTeX tables into pace-results/<HW>/sigmod-oss-1.2.1/.
#
# Submit:
#   sbatch scripts/pace/sigmod-oss.sbatch
#   sbatch --constraint=epyc7513 --export=ALL,HW=epyc7513 scripts/pace/sigmod-oss.sbatch
#   sbatch --export=ALL,DATASET=agnews-mxbai-1024-euclidean,VIBE=1 scripts/pace/sigmod-oss.sbatch
#SBATCH --job-name=epzero-sigmod-oss
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --constraint=gold6226
#SBATCH --partition=coc-cpu,ice-cpu
#SBATCH --time=04:00:00
#SBATCH --output=sigmod-oss-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/pace/env.sh

VENV="$EPZERO_ROOT/.pace-bench"
HW="${HW:-gold6226}"
SUITES="${SUITES:-arrival_bias,presets,shift_fallback,group_commit}"
OUT="$EPZERO_ROOT/pace-results/$HW/sigmod-oss-1.2.1"
mkdir -p "$OUT"

[ -x "$VENV/bin/python" ] || { echo "Run first on login node: bash scripts/pace/bench-env.sh"; exit 1; }

LOCAL_ROOT="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
WORKDIR="${LOCAL_ROOT:?}/epzero-sigmod-${SLURM_JOB_ID:?}"
mkdir -p "$WORKDIR/pkgs" "$WORKDIR/engine-src"
trap 'rm -rf "${WORKDIR:?}"' EXIT

cp -a "$EPZERO_ROOT/engine/CMakeLists.txt" "$EPZERO_ROOT/engine/pyproject.toml" \
      "$EPZERO_ROOT/engine/LICENSE" "$EPZERO_ROOT/engine/src" \
      "$EPZERO_ROOT/engine/include" "$EPZERO_ROOT/engine/python" \
      "$EPZERO_ROOT/engine/tools" "$WORKDIR/engine-src/"
"$VENV/bin/pip" install --quiet --no-deps --upgrade --target "$WORKDIR/pkgs" "$WORKDIR/engine-src"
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

echo "== Epzero OSS 1.2.1 SIGMOD CPU suites ($SUITES) on $HW ($(nproc) cores)"
lscpu > "$OUT/lscpu.txt" 2>/dev/null || true
for suite in ${SUITES//,/ }; do
  echo "-- running suite: $suite"
  PYTHONPATH="$WORKDIR/pkgs" numactl --cpunodebind=0 --membind=0 \
    "$VENV/bin/python" bench/sigmod_harness.py run \
      --suite "$suite" \
      --dataset "$DATASET_ARG" \
      --n "${N:-50000}" \
      --dim "${DIM:-256}" \
      --queries "${QUERIES:-200}" \
      --k "${K:-10}" \
      --threads "$(nproc)" \
      --out "$OUT"
done

PYTHONPATH="$WORKDIR/pkgs" "$VENV/bin/python" bench/sigmod_harness.py report --in "$OUT" --out "$OUT/tables"
echo "== Done: $OUT"

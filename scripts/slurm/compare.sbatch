#!/usr/bin/env bash
# Epzero vs hnswlib vs FAISS (IndexHNSWFlat) on SIFT1M, on a dedicated Gold 6226 node, with
# bench/compare_libs.py's fairness rules (same M/efConstruction, one process, interleaved rounds,
# median QPS, single-threaded search).
#   1. Build all three indexes on every core (timed, cached).
#   2. Measure search from the cached indexes, pinned to one socket and its local memory.
# Result: slurm-results/gold6226/sift1m-compare.json (untracked; copy it back with scp)
#
# Submit from the repository root, after scripts/download_sift1m.sh and scripts/slurm/bench-env.sh:
#   sbatch scripts/slurm/compare.sbatch
#SBATCH --job-name=epzero-compare
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --constraint=gold6226
#SBATCH --partition=coc-cpu,ice-cpu   # the partitions with Gold 6226 nodes
#SBATCH --time=02:00:00
#SBATCH --output=compare-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/slurm/env.sh
VENV="$EPZERO_ROOT/.slurm-bench"
[ -x "$VENV/bin/python" ] || { echo "set up first: bash scripts/slurm/bench-env.sh"; exit 1; }

OUT=slurm-results/gold6226
CACHE=data/indexes/compare-gold6226
DATA_DIR=data/sift
LOCAL_ROOT="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
if [ -n "${LOCAL:-}" ] && [ -n "$LOCAL_ROOT" ] && [ -w "$LOCAL_ROOT" ]; then
  WORK="${LOCAL_ROOT:?}/epzero-compare-${SLURM_JOB_ID:?}"
  mkdir -p "$WORK/cache"
  trap 'rm -rf "${WORK:?}"' EXIT
  CACHE="$WORK/cache"
  if [ ! -f "$DATA_DIR/sift_base.fvecs" ]; then
    echo "== download SIFT1M onto compute node ($WORK)"
    curl -fsSL --retry 3 -o "$WORK/sift.tar.gz" ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz
    tar -xzf "$WORK/sift.tar.gz" -C "$WORK"
    rm -f "$WORK/sift.tar.gz"
    DATA_DIR="$WORK/sift"
  fi
fi
[ -f "$DATA_DIR/sift_base.fvecs" ] || { echo "download first: scripts/download_sift1m.sh (or pass LOCAL=1)"; exit 1; }

# hnswlib compiles with -march=native on this node; Epzero installs from this checkout.
exec 9>"$VENV/.install.lock"
flock 9
"$VENV/bin/pip" install --quiet --no-index --no-build-isolation --no-deps --force-reinstall "$VENV"/src/hnswlib-*.tar.gz
"$VENV/bin/pip" install --quiet --no-deps --force-reinstall "$EPZERO_ROOT/engine"
flock -u 9

mkdir -p "$OUT" "$CACHE"
COMMON=(--data "$DATA_DIR" --cache "$CACHE" --M 16 --efc 200 --threads "$(nproc)")

echo "== build all three on $(nproc) cores"
"$VENV/bin/python" bench/compare_libs.py "${COMMON[@]}" --rounds 1 --ef 10 --out "$OUT/sift1m-compare-build.json"

echo "== search, pinned to socket 0"
numactl --cpunodebind=0 --membind=0 \
  "$VENV/bin/python" bench/compare_libs.py "${COMMON[@]}" --rounds 5 --out "$OUT/sift1m-compare.json"

#!/usr/bin/env bash
# Batched, node-isolated Epzero OSS 1.2.1 benchmark runner for PACE ICE.
#
# Runs a list of benchmark tasks sequentially on ONE exclusive node allocation while installing
# pyglass (-march=native) and epzero strictly into node-local $SLURM_TMPDIR/pkgs (PYTHONPATH) so
# multiple jobs and CPU architectures (gold6226, epyc7513, graniterapids) run IN PARALLEL with
# zero lock contention on shared $EPZERO_ROOT/.pace-bench.
#
# Input:
#   HW         : hardware folder name under pace-results/$HW (default: gold6226)
#   TASKS_FILE : file with one task per line: dataset|k|vibe|tag|libs
#
#SBATCH --job-name=epzero-oss-batch
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --constraint=gold6226
#SBATCH --partition=coc-cpu,ice-cpu
#SBATCH --time=04:00:00
#SBATCH --output=oss-batch-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/pace/env.sh

: "${TASKS_FILE:?pass TASKS_FILE=/path/to/tasks.txt}"
[ -f "$TASKS_FILE" ] || { echo "missing TASKS_FILE: $TASKS_FILE"; exit 1; }

VENV="$EPZERO_ROOT/.pace-bench"
[ -x "$VENV/bin/python" ] || { echo "set up first: bash scripts/pace/bench-env.sh && bash scripts/pace/compete-env.sh"; exit 1; }

HW="${HW:-gold6226}"
LOCAL_ROOT="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
CACHE="${LOCAL_ROOT:?}/epzero-oss-batch-${SLURM_JOB_ID:?}"
LOCAL_PKGS="$CACHE/pkgs"
mkdir -p "$CACHE" "$LOCAL_PKGS"
trap 'rm -rf "${CACHE:?}"' EXIT

echo "=== Node $(hostname) | HW=$HW | cores=$(nproc) | local=$CACHE ($(df -h "$LOCAL_ROOT" | awk 'NR==2{print $4" free"}')) ==="

if [ -d "$VENV/src/pyglass/python" ]; then
  cp -a "$VENV/src/pyglass" "$CACHE/pyglass-src"
  rm -rf "$CACHE/pyglass-src/python/build"
  echo "building node-local pyglass with flags: [$(glass_cflags)]"
  CFLAGS="$(glass_cflags)" CXXFLAGS="$(glass_cflags)" \
    "$VENV/bin/pip" install --quiet --no-cache-dir --no-build-isolation --no-deps --upgrade \
    --target "$LOCAL_PKGS" "$CACHE/pyglass-src/python"
  rm -rf "$CACHE/pyglass-src"
fi

mkdir -p "$CACHE/engine-src"
cp -a "$EPZERO_ROOT/engine/CMakeLists.txt" "$EPZERO_ROOT/engine/pyproject.toml" \
      "$EPZERO_ROOT/engine/LICENSE" "$EPZERO_ROOT/engine/src" \
      "$EPZERO_ROOT/engine/include" "$EPZERO_ROOT/engine/python" \
      "$EPZERO_ROOT/engine/tools" "$CACHE/engine-src/"
echo "building node-local epzero OSS from commit $(git rev-parse --short HEAD)"
"$VENV/bin/pip" install --quiet --no-deps --upgrade \
  --target "$LOCAL_PKGS" "$CACHE/engine-src"
rm -rf "$CACHE/engine-src"

export PYTHONPATH="$LOCAL_PKGS${PYTHONPATH:+:$PYTHONPATH}"
export LOCAL_PKGS
"$VENV/bin/python" - <<'PY'
import os, epzero
pkgs = os.path.realpath(os.environ["LOCAL_PKGS"])
ep_path = os.path.realpath(epzero.__file__)
assert ep_path.startswith(pkgs), f"epzero loaded from wrong path: {ep_path} (expected under {pkgs})"
print(f"verified node-local epzero {epzero.__version__} ({epzero.simd_level()}) at {ep_path}")
try:
    import glass
    gl_path = os.path.realpath(glass.__file__)
    assert gl_path.startswith(pkgs), f"glass loaded from wrong path: {gl_path} (expected under {pkgs})"
    print(f"verified node-local glass at {gl_path}")
except ImportError:
    print("glass not installed in LOCAL_PKGS (skipped)")
PY

OUT="pace-results/$HW"
mkdir -p "$OUT"
lscpu > "$OUT.lscpu.txt" 2>/dev/null || true

WIDE10="10,20,40,80,120,200,300,400,600,800,1000,1200"
WIDE100="100,150,200,300,400,600,800,1000,1200,1600"

prev_dataset=""

run_task() {
  local dataset=$1 k=$2 vibe=$3 tag=$4 libs=$5
  local widths
  widths=$([ "$k" = "100" ] && echo "$WIDE100" || echo "$WIDE10")
  local out_json="$OUT/$dataset-speed-$tag.json"

  echo ""
  echo "======================================================================"
  echo "[$(date -u +%H:%M:%SZ)] TASK: $dataset | k=$k | tag=$tag | HW=$HW"
  echo "  libs: $libs"
  echo "======================================================================"

  if [ -n "$prev_dataset" ] && [ "$prev_dataset" != "$dataset" ]; then
    rm -rf "${CACHE:?}/work-${prev_dataset}"
  fi
  prev_dataset="$dataset"

  local work="$CACHE/work-$dataset"
  local idx_cache="$work/idx-k$k-$tag"
  mkdir -p "$work" "$idx_cache"

  local data="$EPZERO_ROOT/data/ann/$dataset.hdf5"
  if [ ! -f "$data" ]; then
    data="$work/$dataset.hdf5"
    if [ ! -f "$data" ]; then
      if [ "$vibe" = "1" ]; then
        echo "downloading VIBE $dataset.hdf5 -> $data"
        curl -fsSL --retry 3 -o "$data.part" "https://huggingface.co/datasets/vector-index-bench/vibe/resolve/main/$dataset.hdf5"
        mv "$data.part" "$data"
      elif [ "$dataset" = "dbpedia-openai-1000k-angular" ]; then
        echo "downloading + building $dataset on compute node ($work)"
        EPZERO_DBPEDIA_DIR="$work" "$VENV/bin/python" scripts/make_dbpedia.py both
      else
        echo "downloading ann-benchmarks $dataset.hdf5 -> $data"
        curl -fsSL --retry 3 -o "$data.part" "https://ann-benchmarks.com/$dataset.hdf5"
        mv "$data.part" "$data"
      fi
      echo "dataset ready: $data ($(du -h "$data" | cut -f1))"
    else
      echo "reusing cached node-local dataset: $data"
    fi
  fi

  local common=(--data "$data" --cache "$idx_cache" --M 16 --efc 200 --threads "$(nproc)" --libs "$libs" --k "$k" --widths "$widths")
  echo "== build indexes on $(nproc) cores"
  "$VENV/bin/python" bench/compete.py "${common[@]}" --libs "${libs//glass,/}" --build-only --out "$out_json"
  echo "== search, one thread, pinned to socket 0"
  numactl --cpunodebind=0 --membind=0 \
    "$VENV/bin/python" bench/compete.py "${common[@]}" --rounds 3 --out "$out_json"

  rm -rf "$idx_cache"
  echo "[$(date -u +%H:%M:%SZ)] DONE -> $out_json"
}

while IFS='|' read -r dataset k vibe tag libs; do
  [[ -z "${dataset:-}" || "$dataset" == \#* ]] && continue
  run_task "$dataset" "$k" "$vibe" "$tag" "$libs"
done < "$TASKS_FILE"

echo ""
echo "=== ALL TASKS IN $TASKS_FILE COMPLETED ON $HW ==="

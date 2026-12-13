#!/usr/bin/env bash
# Sweep of Epzero's speed experiments beside the shipped index and Glass, on one ann-benchmarks
# dataset, interleaved in one process on a dedicated Gold 6226 (bench/compete.py's rules):
#   epzero-sq8-nav<dims>  walks the graph on 8-bit codes of that many principal directions
#   -r<n>                 re-ranks n candidates with full vectors
#   -avx2                 the integer kernels without AVX-512
#   -fast                 built on the codes instead of the full vectors
#   -fill                 free link slots filled with the closest pruned candidates
#   -after                free link slots filled in one pass after the build
#   -refine               a second pass: every node searches the finished graph and reconnects
#   -p<div>               per-query effort, patience = ef / div
# Each index is built on all cores first, then searched from one pinned thread.
# Result: slurm-results/gold6226/<dataset>-speed.json (untracked; copy it back with scp)
#
# After compete.sbatch has run for the dataset (it reuses that saved SQ8 index):
#   sbatch --export=ALL,DATASET=gist-960-euclidean scripts/slurm/speed.sbatch
#   sbatch --export=ALL,DATASET=dbpedia-openai-1000k-angular scripts/slurm/speed.sbatch
#   sbatch --export=ALL,DATASET=deep-image-96-angular --time=16:00:00 scripts/slurm/speed.sbatch
#   sbatch --export=ALL,DATASET=glove-100-angular scripts/slurm/speed.sbatch
# On another CPU, name it and override the constraint; it then builds its own indexes, in its own folders:
#   sbatch --constraint=<feature> --export=ALL,DATASET=gist-960-euclidean,HW=<name> scripts/slurm/speed.sbatch
# LOCAL=1 puts the indexes on the node's local $TMPDIR (rebuilt every job, scratch untouched).
# VIBE=1 (with LOCAL=1) fetches DATASET from VIBE's HuggingFace repository instead of data/ann/.
# LIBS=a,b,c overrides the sweep; TAG=name keeps a run apart (<dataset>-speed-name.json).
# K=100 measures recall at k = 100 (default 10); WIDTHS=a,b,c replaces the default beam widths.
# Each index holds a full copy of the vectors, so a sweep needs tens of GB of scratch while it runs
# (about 30 GB on GIST1M, 50 GB on DBpedia, 35 GB on DEEP10M). The job deletes its experiment indexes
# when it ends, even after a failure; KEEP=1 keeps them. The shipped SQ8 index stays either way.
#SBATCH --job-name=epzero-speed
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --constraint=gold6226
#SBATCH --partition=coc-cpu,ice-cpu   # the partitions with Gold 6226 nodes
#SBATCH --time=10:00:00
#SBATCH --output=speed-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/slurm/env.sh
: "${DATASET:?pass the dataset: sbatch --export=ALL,DATASET=gist-960-euclidean ...}"
VENV="$EPZERO_ROOT/.slurm-bench"
DATA="data/ann/$DATASET.hdf5"
HW="${HW:-gold6226}"
CACHE="data/indexes/compete-$HW"
LOCAL_ROOT="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
if [ -n "${LOCAL:-}" ] && [ -n "$LOCAL_ROOT" ] && [ -w "$LOCAL_ROOT" ]; then
  # LOCAL=1: datasets and indexes live on the compute node's local disk, keeping scratch free.
  CACHE="${LOCAL_ROOT:?}/epzero-${SLURM_JOB_ID:?}"
  mkdir -p "$CACHE"
  trap 'rm -rf "${CACHE:?}"' EXIT
  echo "local workdir: $CACHE ($(df -h "$LOCAL_ROOT" | awk 'NR==2{print $4" free"}'))"
fi
[ -x "$VENV/bin/python" ] || { echo "set up first: bash scripts/slurm/bench-env.sh && bash scripts/slurm/compete-env.sh"; exit 1; }
if [ -n "${VIBE:-}" ]; then
  # VIBE=1: one of VIBE's modern datasets, fetched from its HuggingFace repository onto the node's own disk
  # (a few GB each, kept off scratch), which LOCAL=1 provides.
  [ "$CACHE" != "data/indexes/compete-$HW" ] || { echo "VIBE=1 needs LOCAL=1"; exit 1; }
  mkdir -p "$CACHE"
  DATA="$CACHE/$DATASET.hdf5"
  curl -fsSL --retry 3 -o "$DATA.part" "https://huggingface.co/datasets/vector-index-bench/vibe/resolve/main/$DATASET.hdf5"
  mv "$DATA.part" "$DATA"
  echo "dataset: $DATASET ($(du -h "$DATA" | cut -f1))"
elif [ ! -f "$DATA" ] && [ -n "${LOCAL:-}" ] && [ "$CACHE" != "data/indexes/compete-$HW" ]; then
  # Standard ann-benchmarks datasets downloaded/built directly on the compute node's local disk.
  mkdir -p "$CACHE"
  DATA="$CACHE/$DATASET.hdf5"
  if [ "$DATASET" = "dbpedia-openai-1000k-angular" ]; then
    echo "== download + build $DATASET on compute node ($CACHE)"
    EPZERO_DBPEDIA_DIR="$CACHE" "$VENV/bin/python" scripts/make_dbpedia.py both
  else
    echo "== download $DATASET onto compute node ($CACHE)"
    curl -fsSL --retry 3 -o "$DATA.part" "https://ann-benchmarks.com/$DATASET.hdf5"
    mv "$DATA.part" "$DATA"
  fi
  echo "dataset: $DATASET ($(du -h "$DATA" | cut -f1))"
fi
[ -f "$DATA" ] || { echo "download first: scripts/download_ann_dataset.sh $DATASET"; exit 1; }
if [ "$HW" = gold6226 ] && [ -z "${LOCAL:-}" ]; then
  ls "$CACHE/$DATASET-epzero-sq8-"*.idx > /dev/null || { echo "run compete.sbatch for $DATASET first"; exit 1; }
fi

case "$DATASET" in
  gist-*)    SWEEP=nav128-r100,nav128-r100-fast,nav128-r100-fast-after,nav128-r100-fast-refine-after,nav128-r100-fast-refine-after-p3,nav192-r100-fast-refine-after,nav96-r100-fast-refine-after,fast-refine ;;
  dbpedia-*) SWEEP=nav384-r100,nav384-r100-fast,nav256-r100-fast-refine-after,nav384-r50-fast-refine-after,nav384-r100-fast-refine-after,nav512-r50-fast-refine-after,nav512-r100-fast-refine-after,fast-refine ;;
  deep-*)    SWEEP=fast,fast-refine,fast-refine-p3 ;;
  glove-*)   SWEEP=fast,fast-refine,fast-refine-p3 ;;
  *)         SWEEP=fast,fill ;;
esac
DEFAULT=epzero-sq8,glass,glass-sq4
for variant in ${SWEEP//,/ }; do DEFAULT+=",epzero-sq8-$variant"; done
LIBS="${LIBS:-$DEFAULT}"
echo "libraries: $LIBS"

# Glass compiles with -march=native: build it on this node's CPU (one job at a time, see compete.sbatch).
exec 9>"$VENV/.install.lock"
flock 9
if [ -d "$VENV/src/pyglass/python" ]; then
  # Compiled for this node: a build left from another CPU (AVX-512 on the Gold) crashed the AMD nodes with
  # an illegal instruction, so drop old objects and pip's cached wheel.
  rm -rf "${VENV:?}/src/pyglass/python/build"
  echo "glass flags: [$(glass_cflags)]"; CFLAGS="$(glass_cflags)" CXXFLAGS="$(glass_cflags)" "$VENV/bin/pip" install --quiet --no-cache-dir --no-build-isolation --no-deps --force-reinstall "$VENV/src/pyglass/python"
fi
"$VENV/bin/pip" install --quiet --no-deps --force-reinstall "$EPZERO_ROOT/engine"
flock -u 9

OUT="slurm-results/$HW"
lscpu > "$OUT.lscpu.txt" 2>/dev/null || true
mkdir -p "$OUT"
COMMON=(--data "$DATA" --cache "$CACHE" --M 16 --efc 200 --threads "$(nproc)" --libs "$LIBS" --k "${K:-10}" ${WIDTHS:+--widths "$WIDTHS"})
cleanup() {
  [ -n "${KEEP:-}" ] || rm -f "${CACHE:?}/${DATASET:?}-epzero-sq8-"{avx2,nav,fast,fill,after,refine}*
}
if [ "$CACHE" = "data/indexes/compete-$HW" ]; then
  trap cleanup EXIT
fi
echo "== build the new indexes on $(nproc) cores"
# Without Glass, which is rebuilt for its search run anyway (see compete.py).
"$VENV/bin/python" bench/compete.py "${COMMON[@]}" --libs "${LIBS//glass,/}" --build-only --out "$OUT/$DATASET-speed${TAG:+-$TAG}.json"
echo "== search, one thread, pinned to socket 0"
numactl --cpunodebind=0 --membind=0 \
  "$VENV/bin/python" bench/compete.py "${COMMON[@]}" --rounds 3 --out "$OUT/$DATASET-speed${TAG:+-$TAG}.json"

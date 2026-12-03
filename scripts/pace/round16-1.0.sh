#!/usr/bin/env bash
# Release 1.0.0 PACE benchmark sweep on dedicated Gold 6226 nodes:
#   1. SIFT1M (Epzero 1.0.0 vs hnswlib vs FAISS via compare.sbatch, when data/sift is present)
#   2. Core ann-benchmarks datasets (GIST1M, DBpedia OpenAI, GloVe-100, DEEP10M) at k = 10 and k = 100
#   3. Core VIBE in-distribution + OOD text-to-image datasets at k = 10 and k = 100
#
# Run once on a login node before submitting:
#   bash scripts/pace/bench-env.sh
#   bash scripts/pace/compete-env.sh
#   scripts/download_sift1m.sh
#   scripts/download_ann_dataset.sh gist-960-euclidean glove-100-angular deep-image-96-angular
#
# Submit as one chained queue (safe against shared .pace-bench installs):
#   bash scripts/pace/round16-1.0.sh
#   AFTER=<job_id> bash scripts/pace/round16-1.0.sh
#   SKIP_DEEP=1 bash scripts/pace/round16-1.0.sh     # skip 16h DEEP10M jobs for faster turnaround
set -euo pipefail

last="${AFTER:-}"
after() { [ -z "$last" ] && echo "" || echo "--dependency=afterany:$last"; }

WIDE100=100,150,200,300,400,600,800,1000,1200,1600
WIDE10=10,20,40,80,120,200,300,400,600,800,1000,1200
ID_LIBS="glass,glass-sq4,epzero-auto-8bit,epzero-auto-half"
OOD_LIBS="glass,glass-sq4,epzero-auto-ood-checkwalk"

chain() {  # libs dataset k widths [VAR=value ...]
  local libs=$1 dataset=$2 k=$3 widths=$4
  shift 4
  last=$(env DATASET="$dataset" K="$k" WIDTHS="$widths" TAG="release100-k$k" LIBS="$libs" LOCAL=1 "$@" \
    sbatch --parsable --export=ALL $(after) scripts/pace/speed.sbatch)
  echo "$last  release100 speed $dataset k=$k on ${HW:-gold6226}"
}

if [ -z "${SKIP_SIFT:-}" ] && [ -f data/sift/sift_base.fvecs ]; then
  last=$(sbatch --parsable $(after) scripts/pace/compare.sbatch)
  echo "$last  release100 compare SIFT1M on gold6226"
else
  echo "skip  SIFT1M compare (set SKIP_SIFT= or run scripts/download_sift1m.sh first)"
fi

for k in 10 100; do
  widths=$([ "$k" = 100 ] && echo "$WIDE100" || echo "$WIDE10")
  # Core ann-benchmarks datasets (skip gracefully if not downloaded yet)
  for dataset in gist-960-euclidean dbpedia-openai-1000k-angular glove-100-angular; do
    if [ -f "data/ann/$dataset.hdf5" ]; then
      chain "$ID_LIBS" "$dataset" "$k" "$widths"
    else
      echo "skip  $dataset k=$k (missing data/ann/$dataset.hdf5)"
    fi
  done
  if [ -z "${SKIP_DEEP:-}" ] && [ -f "data/ann/deep-image-96-angular.hdf5" ]; then
    chain "$ID_LIBS" deep-image-96-angular "$k" "$widths" SBATCH_TIMELIMIT=16:00:00
  fi

  # VIBE modern in-distribution datasets (downloaded onto node-local $TMPDIR)
  for dataset in agnews-mxbai-1024-euclidean arxiv-nomic-768-normalized \
                 gooaq-distilroberta-768-normalized imagenet-clip-512-normalized \
                 yahoo-minilm-384-normalized; do
    chain "$ID_LIBS" "$dataset" "$k" "$widths" VIBE=1
  done

  # VIBE out-of-distribution text-to-image datasets
  for dataset in laion-clip-512-normalized imagenet-align-640-normalized coco-nomic-768-normalized; do
    chain "$OOD_LIBS" "$dataset" "$k" "$widths" VIBE=1
  done
done

echo "Queued 1.0.0 PACE benchmark chain through job $last"

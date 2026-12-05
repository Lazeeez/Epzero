#!/usr/bin/env bash
# Release 1.0.1 PACE benchmark sweep (the engine is the checkout's: run from the v1.0.1 tag or later) on dedicated Gold 6226 nodes.
# ALL heavy work, dataset downloads/builds, and index caches run on the compute node's local
# $SLURM_TMPDIR/$TMPDIR (1 TB) and are deleted on job exit — scratch only receives small JSON logs.
#
# Run once on a login node before submitting (small Python venvs only; no datasets):
#   bash scripts/pace/bench-env.sh
#   bash scripts/pace/compete-env.sh
#
# Submit as one chained queue (safe against shared .pace-bench installs):
#   bash scripts/pace/round16-1.0.sh
#   AFTER=<job_id> bash scripts/pace/round16-1.0.sh
#   SKIP_DEEP=1 bash scripts/pace/round16-1.0.sh     # skip 16h DEEP10M jobs for faster turnaround
#   SKIP_DBPEDIA=1 bash scripts/pace/round16-1.0.sh  # skip DBpedia parquet download+build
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
  last=$(env DATASET="$dataset" K="$k" WIDTHS="$widths" TAG="release101-k$k" LIBS="$libs" LOCAL=1 "$@" \
    sbatch --parsable --export=ALL $(after) scripts/pace/speed.sbatch)
  echo "$last  release101 speed $dataset k=$k on ${HW:-gold6226} (node-local TMPDIR)"
}

if [ -z "${SKIP_SIFT:-}" ]; then
  last=$(env LOCAL=1 sbatch --parsable --export=ALL $(after) scripts/pace/compare.sbatch)
  echo "$last  release101 compare SIFT1M on gold6226 (node-local TMPDIR)"
fi

for k in 10 100; do
  widths=$([ "$k" = 100 ] && echo "$WIDE100" || echo "$WIDE10")

  # Core ann-benchmarks datasets (downloaded directly onto compute-node TMPDIR; zero scratch)
  for dataset in gist-960-euclidean glove-100-angular; do
    chain "$ID_LIBS" "$dataset" "$k" "$widths"
  done
  if [ -z "${SKIP_DBPEDIA:-}" ]; then
    chain "$ID_LIBS" dbpedia-openai-1000k-angular "$k" "$widths"
  fi
  if [ -z "${SKIP_DEEP:-}" ]; then
    chain "$ID_LIBS" deep-image-96-angular "$k" "$widths" SBATCH_TIMELIMIT=16:00:00
  fi

  # VIBE modern in-distribution datasets (downloaded directly onto compute-node TMPDIR)
  for dataset in agnews-mxbai-1024-euclidean arxiv-nomic-768-normalized \
                 gooaq-distilroberta-768-normalized imagenet-clip-512-normalized \
                 yahoo-minilm-384-normalized; do
    chain "$ID_LIBS" "$dataset" "$k" "$widths" VIBE=1
  done

  # VIBE out-of-distribution text-to-image datasets (downloaded directly onto compute-node TMPDIR)
  for dataset in laion-clip-512-normalized imagenet-align-640-normalized coco-nomic-768-normalized; do
    chain "$OOD_LIBS" "$dataset" "$k" "$widths" VIBE=1
  done
done

echo "Queued 1.0.1 PACE benchmark chain through job $last"

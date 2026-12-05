#!/usr/bin/env bash
# Round 17: does nav_rotate (principal directions in a random basis of equal variances) speed up 4-bit
# walks on a dedicated Gold 6226, as it did on the laptop? Same harness, node-local TMPDIR, as round 16.
#
# Predictions, recorded 5 December 2026 before any server run (laptop pilot: 300k-vector samples of
# AG News, arXiv, GIST, DBpedia and COCO, one thread, three interleaved rounds):
#   P1  4-bit: epzero-auto-4bit-rot answers more queries per second than epzero-auto-4bit at recall 0.95
#       (k = 10) on at least 5 of the 7 in-distribution datasets, and is never more than 5% slower.
#   P2  epzero-auto-4bit-rot reaches recall 0.98 on every dataset where epzero-auto-4bit does.
#   P3  8-bit: epzero-auto-8bit-rot is within 5% of epzero-auto-8bit at recall 0.95 on the median dataset
#       (the laptop showed mixed signs, so rotation is NOT expected to help 8-bit walks).
# Decision rules: P1 and P2 hold -> build() turns nav_rotate on whenever it walks 4-bit codes on
# principal directions. P3 fails in favour of rotation on >= 5 of 7 datasets -> consider 8-bit too.
# Otherwise nav_rotate stays an opt-in setting. Datasets where the planner picks no directions
# (GloVe-100) are left out: nav_rotate does nothing there.
#
# Run from the nav-rotate branch, once the bench venvs exist (bash scripts/pace/bench-env.sh and
# compete-env.sh on a login node):
#   bash scripts/pace/round17-rotate.sh
#   AFTER=<job_id> bash scripts/pace/round17-rotate.sh
set -euo pipefail

last="${AFTER:-}"
after() { [ -z "$last" ] && echo "" || echo "--dependency=afterany:$last"; }

WIDE100=100,150,200,300,400,600,800,1000,1200,1600
WIDE10=10,20,40,80,120,200,300,400,600,800,1000,1200
LIBS="glass-sq4,epzero-auto-8bit,epzero-auto-8bit-rot,epzero-auto-4bit,epzero-auto-4bit-rot"

chain() {  # dataset k widths [VAR=value ...]
  local dataset=$1 k=$2 widths=$3
  shift 3
  last=$(env DATASET="$dataset" K="$k" WIDTHS="$widths" TAG="round17-k$k" LIBS="$LIBS" LOCAL=1 "$@" \
    sbatch --parsable --export=ALL $(after) scripts/pace/speed.sbatch)
  echo "$last  round17 $dataset k=$k on ${HW:-gold6226} (node-local TMPDIR)"
}

for k in 10 100; do
  widths=$([ "$k" = 100 ] && echo "$WIDE100" || echo "$WIDE10")
  chain gist-960-euclidean "$k" "$widths"
  if [ -z "${SKIP_DBPEDIA:-}" ]; then
    chain dbpedia-openai-1000k-angular "$k" "$widths"
  fi
  for dataset in agnews-mxbai-1024-euclidean arxiv-nomic-768-normalized gooaq-distilroberta-768-normalized \
                 imagenet-clip-512-normalized yahoo-minilm-384-normalized; do
    chain "$dataset" "$k" "$widths" VIBE=1
  done
done

echo "Queued round 17 (nav_rotate) through job $last"

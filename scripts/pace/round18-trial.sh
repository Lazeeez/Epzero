#!/usr/bin/env bash
# Round 18: the direction-count trial for 4-bit walks, and measure_code_bits with its third arm, on a dedicated
# Gold 6226. Same harness as round 17 (speed.sbatch, node-local TMPDIR), built and calibrated at the run's k.
#
#   epzero-k-8bit      the default walk (8-bit codes)
#   epzero-k-4bit      code_bits=4: the 4-bit and 8-bit rules' direction counts timed on a 100k sample, the faster built
#   epzero-k-4bit-n8   4 bits on the 8-bit rule's count, fixed       } the trial's two candidates,
#   epzero-k-4bit-n4   4 bits on the 4-bit rule's count, fixed       } each built without a trial
#   epzero-k-mcb       measure_code_bits: 8 bits on the 8-bit count and 4 bits on both, timed; the fastest built
#   glass-sq4          Glass's 4-bit walk, the control
#
# Predictions, recorded 7 December 2026 before any server run. Why the trial exists: on the laptop the 4-bit rule
# (95% of the variance) lost on Simple Wikipedia (1248 directions against 448: 0.85x at k = 100, 0.57x at k = 10)
# while winning 1.4-1.9x at k = 100 on arXiv, AG News and CC-News, and no fixed cap fit both. Fresh datasets were
# never used for any tuning; on all five the two rules' counts differ (CelebA 96/544, Landmark 128/352, iNaturalist
# 224/736, CodeSearchNet 128/288, DBpedia 256/672). Tolerance 7%: identical builds differed by up to 7% in round 17.
#   P1  On every fresh dataset and k (10, 100), epzero-k-4bit's QPS at recall 0.95 is within 7% of the faster of
#       epzero-k-4bit-n8 and epzero-k-4bit-n4 (and it reaches 0.95 wherever either does).
#   P2  The same on the tuning datasets where the counts differ (Simple Wikipedia, GIST).
#   P3  On every dataset and k, epzero-k-mcb is within 7% of the fastest of epzero-k-8bit, -4bit-n8 and -4bit-n4.
#   C1  (check, not a decision) the trial-built index is within 7% of the fixed arm with the same count: on the
#       laptop it was 5-18% slower at equal distance counts, most likely the laptop's own variation.
# Decision rules: P1 holds -> the count trial ships in 1.2.0. P1 fails -> no trial; code_bits=4 uses whichever
# fixed count was within 7% of the best on more dataset-k pairs here (ties: the 8-bit rule's, the cheaper build),
# recorded as fitted on round 18. P3 holds -> measure_code_bits is proposed as the default, with its build cost
# (the scorer prints it). P3 fails -> it stays opt-in. C1 fails on 3 or more pairs -> investigate before release.
# Score: python bench/round18_score.py
#
# Run from the final-dev branch, once the bench venvs exist (bash scripts/pace/bench-env.sh and compete-env.sh):
#   bash scripts/pace/round18-trial.sh
#   AFTER=<job_id> bash scripts/pace/round18-trial.sh
set -euo pipefail

last="${AFTER:-}"
after() { [ -z "$last" ] && echo "" || echo "--dependency=afterany:$last"; }

WIDE100=100,150,200,300,400,600,800,1000,1200,1600
WIDE10=10,20,40,80,120,200,300,400,600,800,1000,1200
LIBS="glass-sq4,epzero-k-8bit,epzero-k-4bit,epzero-k-4bit-n8,epzero-k-4bit-n4,epzero-k-mcb"

chain() {  # dataset k widths [VAR=value ...]
  local dataset=$1 k=$2 widths=$3
  shift 3
  last=$(env DATASET="$dataset" K="$k" WIDTHS="$widths" TAG="round18-k$k" LIBS="$LIBS" LOCAL=1 "$@" \
    sbatch --parsable --export=ALL $(after) scripts/pace/speed.sbatch)
  echo "$last  round18 $dataset k=$k on ${HW:-gold6226} (node-local TMPDIR)"
}

for k in 10 100; do
  widths=$([ "$k" = 100 ] && echo "$WIDE100" || echo "$WIDE10")
  for dataset in celeba-resnet-2048-cosine landmark-nomic-768-normalized inaturalist-resnet-2048-cosine \
                 codesearchnet-jina-768-cosine; do
    chain "$dataset" "$k" "$widths" VIBE=1
  done
  chain dbpedia-openai-1000k-angular "$k" "$widths"
  chain simplewiki-openai-3072-normalized "$k" "$widths" VIBE=1
  chain gist-960-euclidean "$k" "$widths"
  chain gooaq-distilroberta-768-normalized "$k" "$widths" VIBE=1
done

echo "Queued round 18 (direction-count trial) through job $last"

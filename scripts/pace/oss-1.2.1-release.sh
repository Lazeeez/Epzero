#!/usr/bin/env bash
# Release 1.2.1 PACE benchmark sweep for Epzero Open Source (run from v1.2.1 tag / freeze commit).
# ALL heavy work, dataset downloads/builds, and index caches run on the compute node's local
# $SLURM_TMPDIR/$TMPDIR and are deleted on job exit — scratch only receives compact JSON/CSV/LaTeX outputs.
#
# One-time login-node setup:
#   bash scripts/pace/bench-env.sh
#   bash scripts/pace/compete-env.sh
#
# Submit:
#   bash scripts/pace/oss-1.2.1-release.sh
#   SKIP_DEEP=1 bash scripts/pace/oss-1.2.1-release.sh       # skip 16h DEEP10M for faster turnaround
#   WITH_GPU=1 bash scripts/pace/oss-1.2.1-release.sh        # also submit the CUDA GPU HNSW suite
#   HW=epyc7513 CONSTRAINT=epyc7513 bash scripts/pace/oss-1.2.1-release.sh
set -euo pipefail

last="${AFTER:-}"
after() { [ -z "$last" ] && echo "" || echo "--dependency=afterany:$last"; }
EXTRA_SBATCH=()
if [ -n "${CONSTRAINT:-}" ]; then
  EXTRA_SBATCH+=(--constraint="$CONSTRAINT")
fi

WIDE100=100,150,200,300,400,600,800,1000,1200,1600
WIDE10=10,20,40,80,120,200,300,400,600,800,1000,1200
ID_LIBS="glass,glass-sq4,epzero-auto-8bit,epzero-auto-4bit-rot,epzero-auto-half"
OOD_LIBS="glass,glass-sq4,epzero-auto-ood-checkwalk"

chain() {  # libs dataset k widths [VAR=value ...]
  local libs=$1 dataset=$2 k=$3 widths=$4
  shift 4
  last=$(env DATASET="$dataset" K="$k" WIDTHS="$widths" TAG="release121-k$k" LIBS="$libs" LOCAL=1 "$@" \
    sbatch --parsable --export=ALL "${EXTRA_SBATCH[@]}" $(after) scripts/pace/speed.sbatch)
  echo "$last  release121 speed $dataset k=$k on ${HW:-gold6226} (node-local TMPDIR)"
}

# 1. SIGMOD CPU systems + ablation suites (arrival_bias, presets, shift_fallback, group_commit)
last=$(sbatch --parsable --export=ALL "${EXTRA_SBATCH[@]}" $(after) scripts/pace/sigmod-oss.sbatch)
echo "$last  release121 sigmod-oss CPU suites on ${HW:-gold6226}"

# 2. SIFT1M head-to-head vs hnswlib & FAISS
if [ -z "${SKIP_SIFT:-}" ]; then
  last=$(env LOCAL=1 sbatch --parsable --export=ALL "${EXTRA_SBATCH[@]}" $(after) scripts/pace/compare.sbatch)
  echo "$last  release121 compare SIFT1M on ${HW:-gold6226} (node-local TMPDIR)"
fi

# 3. Competitive speed sweeps (k = 10 and k = 100)
for k in 10 100; do
  widths=$([ "$k" = 100 ] && echo "$WIDE100" || echo "$WIDE10")

  for dataset in gist-960-euclidean glove-100-angular; do
    chain "$ID_LIBS" "$dataset" "$k" "$widths"
  done
  if [ -z "${SKIP_DBPEDIA:-}" ]; then
    chain "$ID_LIBS" dbpedia-openai-1000k-angular "$k" "$widths"
  fi
  if [ -z "${SKIP_DEEP:-}" ]; then
    chain "$ID_LIBS" deep-image-96-angular "$k" "$widths" SBATCH_TIMELIMIT=16:00:00
  fi

  for dataset in agnews-mxbai-1024-euclidean arxiv-nomic-768-normalized \
                 gooaq-distilroberta-768-normalized imagenet-clip-512-normalized \
                 yahoo-minilm-384-normalized; do
    chain "$ID_LIBS" "$dataset" "$k" "$widths" VIBE=1
  done

  for dataset in laion-clip-512-normalized imagenet-align-640-normalized coco-nomic-768-normalized; do
    chain "$OOD_LIBS" "$dataset" "$k" "$widths" VIBE=1
  done
done

# 4. Optional independent CUDA GPU HNSW suite (runs in parallel on ice-gpu/coc-gpu)
if [ -n "${WITH_GPU:-}" ]; then
  gpu_job=$(sbatch --parsable --export=ALL scripts/pace/sigmod-oss-gpu.sbatch)
  echo "$gpu_job  release121 sigmod-oss-gpu (CUDA FP16 vs SQ8 vs SQ8+rerank)"
fi

echo "Queued Epzero OSS 1.2.1 PACE benchmark chain through job $last"

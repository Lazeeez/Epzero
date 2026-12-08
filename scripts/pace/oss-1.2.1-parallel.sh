#!/usr/bin/env bash
# Parallel Epzero OSS 1.2.1 PACE benchmark suite (independent batched jobs, zero dependencies):
#   - Gold 6226: 11 datasets (8 ID + 3 text->image OOD) at k = 10 and k = 100
#   - Multi-HW: AMD EPYC 7513 + Intel Xeon 6 (Granite Rapids)
#   - SIGMOD CPU systems/ablation suites (arrival_bias, presets, shift_fallback, group_commit)
#   - CUDA GPU HNSW suite on ice-gpu (L40S, override with GPU_GRES=gpu:H100:1)
#   - Optional SIFT1M head-to-head vs hnswlib & FAISS (SKIP_SIFT=1 to omit)
#
# Every job installs into node-local $SLURM_TMPDIR/pkgs so all jobs run in parallel safely.
#
# Usage (from Epzero checkout on PACE):
#   bash scripts/pace/oss-1.2.1-parallel.sh
set -euo pipefail

TASK_DIR="pace-results/.oss-batch-tasks"
mkdir -p "$TASK_DIR"

ID_LIBS="glass,glass-sq4,epzero-auto-8bit,epzero-auto-half,epzero-auto-4bit-rot"
OOD_LIBS="glass,glass-sq4,epzero-auto-ood-checkwalk"

task_file() {
  local name=$1
  shift
  printf '%s\n' "$@" > "$TASK_DIR/$name.txt"
}

task_file oss-k10-a \
  "gist-960-euclidean|10|0|oss121-k10|$ID_LIBS" \
  "glove-100-angular|10|0|oss121-k10|$ID_LIBS" \
  "dbpedia-openai-1000k-angular|10|0|oss121-k10|$ID_LIBS" \
  "agnews-mxbai-1024-euclidean|10|1|oss121-k10|$ID_LIBS" \
  "arxiv-nomic-768-normalized|10|1|oss121-k10|$ID_LIBS"

task_file oss-k10-b \
  "gooaq-distilroberta-768-normalized|10|1|oss121-k10|$ID_LIBS" \
  "imagenet-clip-512-normalized|10|1|oss121-k10|$ID_LIBS" \
  "yahoo-minilm-384-normalized|10|1|oss121-k10|$ID_LIBS" \
  "laion-clip-512-normalized|10|1|oss121-k10|$OOD_LIBS" \
  "coco-nomic-768-normalized|10|1|oss121-k10|$OOD_LIBS" \
  "imagenet-align-640-normalized|10|1|oss121-k10|$OOD_LIBS"

task_file oss-k100-a \
  "gist-960-euclidean|100|0|oss121-k100|$ID_LIBS" \
  "glove-100-angular|100|0|oss121-k100|$ID_LIBS" \
  "dbpedia-openai-1000k-angular|100|0|oss121-k100|$ID_LIBS" \
  "agnews-mxbai-1024-euclidean|100|1|oss121-k100|$ID_LIBS" \
  "arxiv-nomic-768-normalized|100|1|oss121-k100|$ID_LIBS"

task_file oss-k100-b \
  "gooaq-distilroberta-768-normalized|100|1|oss121-k100|$ID_LIBS" \
  "imagenet-clip-512-normalized|100|1|oss121-k100|$ID_LIBS" \
  "yahoo-minilm-384-normalized|100|1|oss121-k100|$ID_LIBS" \
  "laion-clip-512-normalized|100|1|oss121-k100|$OOD_LIBS" \
  "coco-nomic-768-normalized|100|1|oss121-k100|$OOD_LIBS" \
  "imagenet-align-640-normalized|100|1|oss121-k100|$OOD_LIBS"

HW_A=(
  "agnews-mxbai-1024-euclidean|10|1|oss121-hw-k10|$ID_LIBS"
  "agnews-mxbai-1024-euclidean|100|1|oss121-hw-k100|$ID_LIBS"
  "laion-clip-512-normalized|10|1|oss121-hw-k10|$OOD_LIBS"
)
HW_B=(
  "laion-clip-512-normalized|100|1|oss121-hw-k100|$OOD_LIBS"
  "coco-nomic-768-normalized|10|1|oss121-hw-k10|$OOD_LIBS"
  "coco-nomic-768-normalized|100|1|oss121-hw-k100|$OOD_LIBS"
)
task_file oss-multihw "${HW_A[@]}" "${HW_B[@]}"
task_file oss-multihw-a "${HW_A[@]}"
task_file oss-multihw-b "${HW_B[@]}"

submit() {
  local name=$1 hw=$2 part=$3 constraint=$4 tlim=$5 tfile=$6
  local jid
  jid=$(env HW="$hw" TASKS_FILE="$tfile" \
    sbatch --parsable --export=ALL \
      --job-name="$name" \
      --partition="$part" \
      --constraint="$constraint" \
      --time="$tlim" \
      scripts/pace/oss-batch.sbatch)
  echo "  $jid  $name ($hw, $part, $tlim) -> $tfile"
}

echo "=== Submitting Epzero OSS 1.2.1 parallel benchmark jobs ==="
submit "oss-k10-a"   "gold6226"      "coc-cpu,ice-cpu" "gold6226"      "04:00:00" "$TASK_DIR/oss-k10-a.txt"
submit "oss-k10-b"   "gold6226"      "coc-cpu,ice-cpu" "gold6226"      "04:00:00" "$TASK_DIR/oss-k10-b.txt"
submit "oss-k100-a"  "gold6226"      "coc-cpu,ice-cpu" "gold6226"      "04:00:00" "$TASK_DIR/oss-k100-a.txt"
submit "oss-k100-b"  "gold6226"      "coc-cpu,ice-cpu" "gold6226"      "04:00:00" "$TASK_DIR/oss-k100-b.txt"
submit "oss-epyc"    "epyc7513"      "coc-cpu,ice-cpu" "epyc7513"      "03:00:00" "$TASK_DIR/oss-multihw.txt"
submit "oss-gnr-a"   "graniterapids" "ice-cpu"         "graniterapids" "02:30:00" "$TASK_DIR/oss-multihw-a.txt"
submit "oss-gnr-b"   "graniterapids" "ice-cpu"         "graniterapids" "02:30:00" "$TASK_DIR/oss-multihw-b.txt"

sig_cpu=$(sbatch --parsable --export=ALL scripts/pace/sigmod-oss.sbatch)
echo "  $sig_cpu  epzero-sigmod-oss (gold6226, CPU SIGMOD suites)"

GPU_OPT=()
if [ -n "${GPU_GRES:-}" ]; then
  GPU_OPT+=(--gres="$GPU_GRES")
fi
sig_gpu=$(sbatch --parsable --export=ALL "${GPU_OPT[@]}" scripts/pace/sigmod-oss-gpu.sbatch)
echo "  $sig_gpu  epzero-gpu-oss (ice-gpu, CUDA GPU HNSW suite)"

if [ -z "${SKIP_SIFT:-}" ]; then
  sift_job=$(env LOCAL=1 sbatch --parsable --export=ALL scripts/pace/compare.sbatch)
  echo "  $sift_job  oss-compare-sift1m (gold6226, SIFT1M vs hnswlib & FAISS)"
fi

echo "Done. All OSS 1.2.1 jobs submitted in parallel; results land in pace-results/<hw>/."

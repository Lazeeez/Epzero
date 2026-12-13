#!/usr/bin/env bash
#SBATCH --job-name=epz-paired-cpu
#SBATCH --partition=coc-cpu,ice-cpu
#SBATCH --constraint=gold6226
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --cpus-per-task=24
#SBATCH --mem=90G
#SBATCH --time=08:00:00
#SBATCH --output=paired-%j.log
set -euo pipefail
umask 077
module purge
module load gcc/13.3.0
cd "${SLURM_SUBMIT_DIR:?}/.."
packet=$PWD
sha256sum -c SHA256SUMS
(cd inputs && sha256sum -c build-inputs.sha256)
py="${BENCH_ROOT:?}/.slurm-bench/bin/python"
export PATH="$BENCH_ROOT/.slurm-tools/bin:$PATH"
export PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:?}" CMAKE_BUILD_PARALLEL_LEVEL=6
unset PYTHONPATH
work=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/epzero-paired.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
job="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-smoke}-r${SLURM_RESTART_COUNT:-0}"
receipt="$packet/results/$job"
mkdir "$receipt"
cp sources.json SHA256SUMS inputs/build-inputs.sha256 inputs/glass.commit "$receipt/"
lscpu > "$receipt/cpu.txt"
"$py" -m pip freeze > "$receipt/base-packages.txt"
{
  hostname
  g++ --version
  cmake --version
  "$py" --version
  taskset -pc $$
} > "$receipt/toolchain.txt"
install=("$py" -m pip install --no-cache-dir --no-index --no-build-isolation --no-deps)
"${install[@]}" --target "$work/tools" "$packet"/inputs/wheels/*.whl
export PYTHONPATH="$work/tools"
mkdir "$work/glass-src"
tar -xzf inputs/glass.tar.gz -C "$work/glass-src"
flags=""
if ! printf '{vex} vpdpwssd %%ymm2, %%ymm1, %%ymm0\n' | g++ -x assembler -c - -o /dev/null 2>/dev/null; then
  flags=-mno-avxvnni
fi
CFLAGS="$flags" CXXFLAGS="$flags" "${install[@]}" --target "$work/common" "$work/glass-src/python" "$packet/inputs/hnswlib-0.8.0.tar.gz"
for edition in oss pro; do
  mkdir "$work/$edition-src"
  tar -xzf "$edition.tar.gz" -C "$work/$edition-src"
  "${install[@]}" --target "$work/$edition" -Ccmake.define.EPZERO_BUILD_CUDA=OFF "$work/$edition-src/engine"
done
unset PYTHONPATH
args=(--threads "$SLURM_CPUS_PER_TASK" --packages "$work" --out "$receipt/measurements")
if [[ ${PAIRED_SMOKE:-0} == 1 ]]; then
  args+=(--smoke --k 10 --data "$work/smoke.hdf5")
else
  datasets=(gist-960-euclidean gooaq-distilroberta-768-normalized coco-nomic-768-normalized)
  i=${SLURM_ARRAY_TASK_ID:?}
  dataset=${datasets[i % 6 / 2]}
  k=10
  if (( i % 2 )); then k=100; fi
  (cd inputs/data && sha256sum -c "$dataset.hdf5.sha256")
  args+=(--data "$packet/inputs/data/$dataset.hdf5" --k "$k" --replicate "$((i / 6))")
fi
cd "$work"
"$py" "$packet/paired.py" "${args[@]}"

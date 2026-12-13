#!/usr/bin/env bash
# Run on the Slurm login node from a newly unpacked private campaign directory.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
if [[ -e results/smoke.job || -e results/full.job ]]; then echo "Existing submission receipts in results" >&2; exit 1; fi
sha256sum -c SHA256SUMS
: "${BENCH_ROOT:?set BENCH_ROOT to the existing Epzero benchmark checkout}"
BENCH_ROOT=$(realpath "$BENCH_ROOT")
export BENCH_ROOT
py="$BENCH_ROOT/.slurm-bench/bin/python"
"$py" -c 'import sys, faiss, h5py, numpy; assert sys.version_info >= (3, 11)'
test -x "$BENCH_ROOT/.slurm-tools/bin/cmake"
test -x "$BENCH_ROOT/.slurm-tools/bin/ninja"
mkdir -p inputs/wheels inputs/data results
glass=d2296ec447d2374ee8f88c6d3b85be1b1e434ad3
git -C "$BENCH_ROOT/.slurm-bench/src/pyglass" archive "$glass" | gzip > inputs/glass.tar.gz.part
mv inputs/glass.tar.gz.part inputs/glass.tar.gz
cp "$BENCH_ROOT/.slurm-bench/src/hnswlib-0.8.0.tar.gz" inputs/
"$py" -m pip download --only-binary=:all: -d inputs/wheels 'scikit-build-core>=0.10' 'pybind11>=2.13,<3' 'setuptools<81' wheel
for dataset in gist-960-euclidean gooaq-distilroberta-768-normalized coco-nomic-768-normalized; do
  dst="inputs/data/$dataset.hdf5"
  if [[ -s $dst ]]; then continue; fi
  if [[ -s $BENCH_ROOT/data/ann/$dataset.hdf5 ]]; then
    ln -s "$BENCH_ROOT/data/ann/$dataset.hdf5" "$dst"
  else
    url="https://huggingface.co/datasets/vector-index-bench/vibe/resolve/main/$dataset.hdf5"
    if [[ $dataset == gist-960-euclidean ]]; then url="https://ann-benchmarks.com/$dataset.hdf5"; fi
    curl -fLsS --retry 3 -o "$dst.part" "$url"
    mv "$dst.part" "$dst"
  fi
done
"$py" -c 'from pathlib import Path; from paired import check_data; [check_data(p, 100, False) for p in Path("inputs/data").glob("*.hdf5")]'
(cd inputs && sha256sum glass.tar.gz hnswlib*.tar.gz wheels/*.whl > build-inputs.sha256)
(cd inputs/data && for data in *.hdf5; do sha256sum "$data" > "$data.sha256"; done)
printf '%s\n' "$glass" > inputs/glass.commit
cd results
# Save scheduler receipts immediately so a failed second submission can be retried independently.
smoke=$(sbatch --parsable --job-name=epz-pair-smoke --time=00:40:00 --export=ALL,PAIRED_SMOKE=1 ../run.sbatch)
printf '%s\n' "$smoke" | tee smoke.job
full=$(sbatch --parsable --dependency="afterok:${smoke%%;*}" --kill-on-invalid-dep=yes --array=0-17%2 --export=ALL,PAIRED_SMOKE=0 ../run.sbatch)
printf '%s\n' "$full" | tee full.job

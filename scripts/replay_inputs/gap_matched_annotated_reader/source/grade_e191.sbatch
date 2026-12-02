#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-milan
#SBATCH --job-name=kam-e191-gap-grade
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:05:00
set -euo pipefail
umask 077
stage=$1
role=$2
run=$3
input_receipt=$4
source_sha=$5
seal=$6
gold=$7
out=$8
cd "$stage"
sha256sum -c SOURCES.sha256 --quiet
test "$(sha256sum "$input_receipt" | cut -c1-64)" = "$source_sha"
test "$(sha256sum "$run/score-seal.json" | cut -c1-64)" = "$seal"
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$stage"
exec python -B grade.py --role "$role" --run "$run" --source "$input_receipt" --source-sha "$source_sha" \
  --seal "$seal" --gold "$gold" --output "$out"

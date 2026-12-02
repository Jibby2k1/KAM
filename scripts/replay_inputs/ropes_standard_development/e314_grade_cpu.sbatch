#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --job-name=kam-ropes-e314-grade
set -euo pipefail
umask 077
stage=$1
source_receipt=$2
source_pin=$3
work=$4
custody=$5
output=$6
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
grade_args=(
    --source "$source_receipt"
    --source-pin "$source_pin"
    --work "$work"
    --gold "$custody/gold.json"
    --author "$custody/author-evaluate-ropes.py"
    --output "$output"
)
exec python -B "$stage/grade_e314.py" "${grade_args[@]}"

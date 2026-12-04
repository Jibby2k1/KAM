#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
[[ $# == 1 && "$1" =~ ^[a-f0-9]{64}$ && "${SLURM_JOB_PARTITION:?}" == hpg-default && -z "${SLURM_JOB_GPUS:-}" ]]
stage=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
original=$base/kam_census_ohio_stock_results_v2
model=/blue/bala1s/$USER/kam_llama3_factorial_v1
results=$base/kam_census_ohio_token_classes_results_v1
cd "$stage"
printf '%s  %s\n' "$1" SOURCE.sha256 | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
exec python -BWerror first_token_classes.py --worker "$original/stock-54248741/stock-worker.safe.json" \
  --tape "$original/stock-54248741/stock-scores.private.json" --grade "$original/ohio-stock-grade-54249253.safe.json" \
  --tokenizer "$model/model/tokenizer.json" --out "$results/first-token-classes-$SLURM_JOB_ID.safe.json"

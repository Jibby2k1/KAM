#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --job-name=kam-e340-cpu-gates
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
pin=$2
parent=$(cd "$3" && pwd)
ancestor_receipt=$4
canary=$5
phase=$6
shift 6
case "$phase" in prepare|reduce) ;; *) exit 22 ;; esac
cd "$stage"
printf '%s  E340_TRAINING_STAGE.sha256\n' "$pin" | sha256sum -c --quiet
sha256sum -c --quiet E340_TRAINING_STAGE.sha256
module load pytorch/2.8.0
export PYTHONPATH="$parent/parent_e320/parent_e290/engine"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec python -B run_e340.py --stage-pin "$pin" --e337-stage "$parent" --e337-safe "$ancestor_receipt" \
    --canary "$canary" "$phase" "$@"

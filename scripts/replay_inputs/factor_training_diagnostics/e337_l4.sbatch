#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:12:00
#SBATCH --job-name=kam-e337-audit
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
stage_pin=$2
shift 2
cd "$stage"
printf '%s  E337_STAGE.sha256\n' "$stage_pin" | sha256sum -c --quiet
sha256sum -c E337_STAGE.sha256 --quiet
module load pytorch/2.8.0
export PYTHONPATH="$stage/parent_e320/parent_e290/engine"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec python -B run_e337.py --stage-pin "$stage_pin" "$@"

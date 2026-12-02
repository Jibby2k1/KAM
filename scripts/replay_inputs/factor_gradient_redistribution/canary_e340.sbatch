#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --job-name=kam-e340-canary
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
stage_pin=$2
parent=$(cd "$3" && pwd)
safe=$4
output=$5
cd "$stage"
printf '%s  E340_STAGE.sha256\n' "$stage_pin" | sha256sum -c --quiet
sha256sum -c E340_STAGE.sha256 --quiet
module load pytorch/2.8.0
export PYTHONPATH="$parent/parent_e320/parent_e290/engine"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec python -B canary_e340.py --e337-stage "$parent" --e337-safe "$safe" --output "$output" --owner-generated-canary-authorized

#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --job-name=kam-e308-teacher-recovery
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
manifest=$2
fit=$(cd "$3" && pwd)
output=$(cd "$(dirname "$4")" && pwd)/$(basename "$4")
cd "$stage"
printf '%s  E308_STAGE.sha256\n' "$manifest" | sha256sum -c --quiet
sha256sum -c E308_STAGE.sha256 --quiet
module load pytorch/2.8.0
export PYTHONPATH="$stage/engine"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec python -B run_e308.py --fit-work "$fit" --output "$output"

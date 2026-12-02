#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:08:00
#SBATCH --job-name=kam-e316-sign-census
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
manifest=$2
fit=$(cd "$3" && pwd)
output=$(cd "$(dirname "$4")" && pwd)/$(basename "$4")
cd "$stage"
printf '%s  E316_STAGE.sha256\n' "$manifest" | sha256sum -c --quiet
sha256sum -c E316_STAGE.sha256 --quiet
module load pytorch/2.8.0
export PYTHONPATH="$stage/parent_e308/engine"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec python -B run_e316.py --fit-work "$fit" --output "$output"

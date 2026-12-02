#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:09:00
#SBATCH --array=0-2%2
#SBATCH --job-name=kam-e265-k1-exact-long
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
out=$(cd "$2" && pwd)
manifest=$3
slot=$SLURM_ARRAY_TASK_ID
cd "$stage"
printf '%s  %s\n' "$manifest" E265_STAGE.sha256 | sha256sum -c --quiet
sha256sum -c E265_STAGE.sha256 --quiet
sha256sum -c E258_STAGE.sha256 --quiet
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TRITON_CACHE_DIR="$out/triton-$SLURM_JOB_ID-$slot"
export PYTHONPATH="$stage:$stage/scripts"
exec python -B run_e265.py --slot "$slot" --output "$out/run-$SLURM_JOB_ID-$slot"

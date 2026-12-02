#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:04:00
#SBATCH --job-name=kam-e251-gated-key
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
out=$2
manifest=$3
history=/blue/bala1s/rvalle1/kam_tinystories_l4_pilot_dec01_v1/historical
ld02=/blue/uf-dsi/rvalle1/kam_tinystories_representation_dec01_v1
cd "$stage"
printf '%s  %s\n' "$manifest" E251_GPU_STAGE.sha256 | sha256sum -c --quiet
sha256sum -c E251_GPU_STAGE.sha256 --quiet
sha256sum -c E251_CPU_STAGE.sha256 --quiet
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec python -B readiness_e251.py --history "$history" --ld02 "$ld02" --output "$out/run-$SLURM_JOB_ID"

#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-milan
#SBATCH --job-name=kam-e260-gap-orientation
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:05:00
set -euo pipefail
umask 077
stage=$(cd "${1:?E260 stage}" && pwd)
work=$(cd "${2:?existing private output area}" && pwd)
manifest=${3:?E260 stage manifest SHA-256}
shift 3
cd "$stage"
printf '%s  %s\n' "$manifest" E260_STAGE.sha256 | sha256sum -c --quiet
sha256sum -c E260_STAGE.sha256 --quiet
module load pytorch/2.8.0
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python -B audit_e260.py --output "$work/aggregate-$SLURM_JOB_ID.json" "$@"

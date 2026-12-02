#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --job-name=kam-dream-e361-audit
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
manifest=$2
shift 2
cd "$stage"
printf '%s  E361_COMPUTE.sha256\n' "$manifest" | sha256sum -c --quiet
sha256sum -c --quiet E361_COMPUTE.sha256
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python -B audit_e361.py "$@"

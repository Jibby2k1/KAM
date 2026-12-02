#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --array=0-29%2
#SBATCH --job-name=kam-e363-bounded-fit
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
pin=$2
out=$3
source=/blue/uf-dsi/rvalle1/kam_e337_factor_telemetry_20261202_v1
parent=/blue/uf-dsi/rvalle1/kam_e340_factor_balance_20261202_v1
replay=/blue/uf-dsi/rvalle1/kam_e349_adamw_alignment_20261202_v1
gate=/blue/uf-dsi/rvalle1/kam_e360_bounded_cross_20261202_v1

cd "$stage"
printf '%s  E363_STAGE.sha256\n' "$pin" | sha256sum -c --quiet
sha256sum -c --quiet E363_STAGE.sha256
module load pytorch/2.8.0
export PYTHONPATH="$source/stage-v1/parent_e320/parent_e290/engine"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec python -B run_e363.py --e349-stage "$replay/stage-v1" --e340-stage "$parent/training-stage-v1" \
  --e337-stage "$source/stage-v1" --e337-safe "$source/development-telemetry-v1/development-telemetry.safe.json" \
  --canary "$parent/generated-v1.json" --prepared "$parent/prepared-v1.safe.json" --output "$out" \
  --cell "$SLURM_ARRAY_TASK_ID" --e340-development "$parent/development-v1.safe.json" \
  --e363-canary "$gate/generated-v1.safe.json" \
  --e363-canary-sha256 2ad230cf2eb4be21fd3f94224d75ddde8e295262757954515cf325596e4a01a8

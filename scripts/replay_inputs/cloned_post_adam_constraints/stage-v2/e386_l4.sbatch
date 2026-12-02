#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --array=0-1%2
#SBATCH --job-name=kam-e386-post-adam
set -euo pipefail
umask 077
root=$1
pin=$2
cd "$root/stage-v2"
printf '%s  E386_STAGE.sha256\n' "$pin" | sha256sum -c --quiet
sha256sum -c --quiet E386_STAGE.sha256
base=/blue/uf-dsi/rvalle1
e337="$base/kam_e337_factor_telemetry_20261202_v1"
e340="$base/kam_e340_factor_balance_20261202_v1"
e349="$base/kam_e349_adamw_alignment_20261202_v1"
e360="$base/kam_e360_bounded_cross_20261202_v1"
e374="$base/kam_e374_clone_radial_20261202_v1"
e376="$base/kam_e376_radial_tangent_training_20261202_v1"
arches=(K4-adaptive T1-adaptive)
arch=${arches[$SLURM_ARRAY_TASK_ID]}
module load pytorch/2.8.0
export PYTHONPATH="$e337/stage-v1/parent_e320/parent_e290/engine"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec python -B run_e386.py --stage-sha256 "$pin" --arch "$arch" --output "$root/$arch.safe.json" \
  --e374-stage "$e374/stage-v1" --e374-canary "$e374/generated-v1.safe.json" --e376-safe "$e376/development-v1.safe.json" \
  --e360-stage "$e360/generated-v1" --e349-stage "$e349/stage-v1" --e340-stage "$e340/training-stage-v1" \
  --e337-stage "$e337/stage-v1" --e337-safe "$e337/development-telemetry-v1/development-telemetry.safe.json" \
  --canary "$e340/generated-v1.json" --prepared "$e340/prepared-v1.safe.json"

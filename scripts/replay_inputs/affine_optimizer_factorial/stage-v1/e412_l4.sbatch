#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --array=0-1%2
#SBATCH --job-name=kam-e412-decay-preconditioner
set -euo pipefail
umask 077
root=$1
pin=$2
cd "$root/stage-v1"
printf '%s  E412_STAGE.sha256\n' "$pin" | sha256sum -c --quiet
sha256sum -c --quiet E412_STAGE.sha256
base=/blue/uf-dsi/rvalle1
e337="$base/kam_e337_factor_telemetry_20261202_v1"
e340="$base/kam_e340_factor_balance_20261202_v1"
e349="$base/kam_e349_adamw_alignment_20261202_v1"
e360="$base/kam_e360_bounded_cross_20261202_v1"
e374="$base/kam_e374_clone_radial_20261202_v1"
e376="$base/kam_e376_radial_tangent_training_20261202_v1"
e386="$base/kam_e386_post_adam_20261202_v2"
e400="$base/kam_e400_affine_head_20261202_v1"
e404="$base/kam_e404_drift_20261202_v1"
e408="$base/kam_e408_moving_head_20261202_v1"
arches=(K4-adaptive T1-adaptive)
arch=${arches[$SLURM_ARRAY_TASK_ID]}
module load pytorch/2.8.0
export PYTHONPATH="$e337/stage-v1/parent_e320/parent_e290/engine"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -B fixture_e412.py > "$root/fixture-$arch.safe.json"
cmp GENERATED_E412.safe.json "$root/fixture-$arch.safe.json"
exec python -B run_e412.py --e408-terminal "$e408/$arch.safe.json" --stage-sha256 "$pin" --e386-stage "$e386/stage-v2" --e400-stage "$e400/stage-v1" --e404-terminal "$e404/$arch.safe.json" --arch "$arch" --output "$root/$arch.safe.json" \
  --e374-stage "$e374/stage-v1" --e374-canary "$e374/generated-v1.safe.json" --e376-safe "$e376/development-v1.safe.json" \
  --e360-stage "$e360/generated-v1" --e349-stage "$e349/stage-v1" --e340-stage "$e340/training-stage-v1" \
  --e337-stage "$e337/stage-v1" --e337-safe "$e337/development-telemetry-v1/development-telemetry.safe.json" \
  --canary "$e340/generated-v1.json" --prepared "$e340/prepared-v1.safe.json"

#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --qos=uf-dsi
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --job-name=kam-e349-actual-adamw
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
pin=$2
root=$(cd "$3" && pwd)
phase=$4
shift 4
parent=/blue/uf-dsi/rvalle1/kam_e340_factor_balance_20261202_v1
earlier=/blue/uf-dsi/rvalle1/kam_e337_factor_telemetry_20261202_v1
cd "$stage"
printf '%s  E349_L4.sha256\n' "$pin" | sha256sum -c --quiet
sha256sum -c --quiet E349_L4.sha256
module load pytorch/2.8.0
export PYTHONPATH="$earlier/stage-v1/parent_e320/parent_e290/engine"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
inputs=(--e340-stage "$parent/training-stage-v1" --e337-stage "$earlier/stage-v1"
        --e337-safe "$earlier/development-telemetry-v1/development-telemetry.safe.json"
        --canary "$parent/generated-v1.json" --prepared "$parent/prepared-v1.safe.json")
case "$phase" in
  canary)
    exec python -B replay_e349.py "${inputs[@]}" canary --output "$root/generated-v1.safe.json"
    ;;
  replay)
    idx=$SLURM_ARRAY_TASK_ID
    printf -v out '%s/fit-replay-v1/cell-%02d.safe.json' "$root" "$idx"
    exec python -B replay_e349.py "${inputs[@]}" replay --cell "$idx" --output "$out" \
      --e349-canary "$root/generated-v1.safe.json" --e349-canary-sha256 "$1" \
      --parent-development "$parent/development-v1.safe.json" --parent-development-sha256 "$2" \
      --parent-cells "$parent/fits-v1"
    ;;
  *) exit 2 ;;
esac

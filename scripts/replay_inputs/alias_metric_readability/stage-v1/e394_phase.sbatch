#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --job-name=kam-e394-alias
set -euo pipefail
phase=$1
stage=$2
pin=$3
work=$4
shift 4
if [[ "$phase" == canary ]]; then
  exec bash "$stage/launch_e394.sh" "$phase" "$stage" "$pin" "$@" --output "$work"
fi
test "$phase" = fit || test "$phase" = infer
printf -v suffix 'cell-%02d' "${SLURM_ARRAY_TASK_ID:?}"
exec bash "$stage/launch_e394.sh" "$phase" "$stage" "$pin" "$@" \
  --output "$work/$suffix" --cell "$SLURM_ARRAY_TASK_ID"

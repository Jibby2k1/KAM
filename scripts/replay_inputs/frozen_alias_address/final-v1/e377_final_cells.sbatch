#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:12:00
#SBATCH --array=0-19%2
#SBATCH --job-name=kam-e377-final-readout
set -euo pipefail
if (( $# < 3 )); then printf 'Final stage, pin and output root required\n' >&2; exit 2; fi
stage=$1
pin=$2
root=$3
shift 3
printf -v suffix 'cell-%02d' "${SLURM_ARRAY_TASK_ID:?}"
exec bash "$stage/launch_final_e377.sh" infer "$stage" "$pin" "$@" \
  --output "$root/$suffix" --cell "$SLURM_ARRAY_TASK_ID"

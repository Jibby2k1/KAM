#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --qos=uf-dsi
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:12:00
#SBATCH --array=0-19%2
#SBATCH --job-name=kam-e377-readout-dev
set -euo pipefail
if (( $# < 8 )); then printf 'Phase stage dependencies and cell root required\n' >&2; exit 2; fi
work=$8
shifted=("${@:9}")
printf -v suffix 'cell-%02d' "${SLURM_ARRAY_TASK_ID:?}"
exec bash "$1/launch_e377.sh" dev-cell "${@:1:7}" "${shifted[@]}" \
  --output "$work/$suffix" --cell "$SLURM_ARRAY_TASK_ID"

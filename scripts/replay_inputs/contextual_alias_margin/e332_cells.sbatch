#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:12:00
#SBATCH --array=0-59%2
#SBATCH --job-name=kam-e332-cells
set -euo pipefail
umask 077
cd "$(cd "$1" && pwd)"
pin=$2
logs=$3
shift 3
out=$(printf '%s/cell-%02d.json' "$logs" "$SLURM_ARRAY_TASK_ID")
printf '%s  E332_STAGE.sha256\n' "$pin" | sha256sum -c --quiet
sha256sum -c --quiet E332_STAGE.sha256
source parent_e322/e301/e301_env.sh
exec python -B run_e332.py --stage-pin "$pin" cell --cell "$SLURM_ARRAY_TASK_ID" --output "$out" "$@"

#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --qos=uf-dsi
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:12:00
#SBATCH --array=0-19%2
#SBATCH --job-name=kam-e357-key-causal
set -euo pipefail
stage=$1
pin=$2
ancestor=$3
cells=$(cd "$4" && pwd)
shift 4
cell=$SLURM_ARRAY_TASK_ID
printf -v output '%s/cell-%02d.safe.json' "$cells" "$cell"
exec bash "$stage/launch_e357.sh" cell "$stage" "$pin" "$ancestor" --cell "$cell" --output "$output" "$@"

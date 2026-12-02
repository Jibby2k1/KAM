#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --qos=uf-dsi
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:12:00
#SBATCH --array=0-19%2
#SBATCH --job-name=kam-e364-oracle-values
set -euo pipefail
stage=$1
pin=$2
e357=$3
e332=$4
aggregate=$5
cells=$(cd "$6" && pwd)
shift 6
cell=$SLURM_ARRAY_TASK_ID
printf -v output '%s/cell-%02d.json' "$cells" "$cell"
exec bash "$stage/launch_e364.sh" cell "$stage" "$pin" "$e357" "$e332" "$aggregate" \
  --cell "$cell" --output "$output" "$@"

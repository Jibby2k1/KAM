#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --qos=uf-dsi
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:10:00
#SBATCH --job-name=kam-e373-l4-bf16
set -euo pipefail
exec bash "$1/launch_e373.sh" l4 "$@"

#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --qos=uf-dsi
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:08:00
#SBATCH --job-name=kam-e364-oracle-aggregate
set -euo pipefail
exec bash "$1/launch_e364.sh" reduce "$@"

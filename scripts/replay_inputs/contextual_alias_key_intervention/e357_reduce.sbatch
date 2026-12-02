#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --qos=uf-dsi
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:08:00
#SBATCH --job-name=kam-e357-key-causal-aggregate
set -euo pipefail
exec bash "$1/launch_e357.sh" reduce "$@"

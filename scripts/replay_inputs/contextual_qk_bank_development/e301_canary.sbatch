#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:08:00
#SBATCH --job-name=kam-e301-qk-canary
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
manifest=$2
output=$3
cd "$stage"
printf '%s  E301_STAGE.sha256\n' "$manifest" | sha256sum -c --quiet
sha256sum -c E301_STAGE.sha256 --quiet
source e301_env.sh
exec python -B run_e301.py --plan-pin "$E301_PLAN" canary --device cuda --output "$output"

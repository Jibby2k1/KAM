#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --job-name=kam-e315-operand-access
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
manifest=$2
fit=$(cd "$3" && pwd)
output=$4
cd "$stage"
printf '%s  E315_STAGE.sha256\n' "$manifest" | sha256sum -c --quiet
sha256sum -c E315_STAGE.sha256 --quiet
source e301/e301_env.sh
exec python -B run_e315.py --fit-work "$fit" --output "$output"

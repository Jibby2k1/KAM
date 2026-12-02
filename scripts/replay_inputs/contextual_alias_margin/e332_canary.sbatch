#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:12:00
#SBATCH --job-name=kam-e332-admit
set -euo pipefail
umask 077
cd "$(cd "$1" && pwd)"
pin=$2
shift 2
printf '%s  E332_STAGE.sha256\n' "$pin" | sha256sum -c --quiet
sha256sum -c --quiet E332_STAGE.sha256
source parent_e322/e301/e301_env.sh
exec python -B run_e332.py --stage-pin "$pin" canary "$@"

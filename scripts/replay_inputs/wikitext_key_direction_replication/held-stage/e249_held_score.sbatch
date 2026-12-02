#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:10:00
#SBATCH --job-name=kam-e249-held-score
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
source "$stage/prepare_e249_held.sh"
prepare_e249_held "$1" "$2" "$3" "$4" "$5"
exec python -B score_held_e249.py "${readiness[@]}" --history "$history" --history-manifest "$history_manifest" \
  --fit-release "$6" --fit-release-sha256 "$7" --wire-receipt "$8" --wire-receipt-sha256 "$9" \
  --fit-root "${10}" --output "${11}"

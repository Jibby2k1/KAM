#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --time=00:18:00
#SBATCH --job-name=kam-e249-fit-audit
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
source "$stage/prepare_e249_held.sh"
prepare_e249_held "$1" "$2" "$3" "$4" "$5"
export CUDA_VISIBLE_DEVICES=""
exec python -B custody_e249.py audit "${readiness[@]}" --history "$history" --history-manifest "$history_manifest" \
  --fit-root "$6" --fit-payload "$7" --output "$8"

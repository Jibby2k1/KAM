#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --time=00:12:00
#SBATCH --job-name=kam-e249-held-release
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
source "$stage/prepare_e249_held.sh"
prepare_e249_held "$1" "$2" "$3" "$4" "$5"
export CUDA_VISIBLE_DEVICES=""
python_path=${11:-python}
exec "$python_path" -B custody_e249.py release "${readiness[@]}" --fit-release "$6" --fit-release-sha256 "$7" \
  --held-plan "$8" --candidate "$9" --output "${10}"

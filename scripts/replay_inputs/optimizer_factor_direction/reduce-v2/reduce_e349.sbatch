#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:06:00
#SBATCH --job-name=kam-e349-direction-reducer
set -euo pipefail
umask 077
root=$(cd "$1" && pwd)
stage=$(cd "$root/reduce-v2" && pwd)
source_pin=$2
canary_pin=$3
parent_pin=$4
cd "$stage"
printf '%s  E349_REDUCER.sha256\n' "$source_pin" | sha256sum -c --quiet
sha256sum -c --quiet E349_REDUCER.sha256
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python -B reduce_e349.py --cells "$root/fit-replay-v1" \
  --parent-development /blue/uf-dsi/rvalle1/kam_e340_factor_balance_20261202_v1/development-v1.safe.json \
  --parent-development-sha256 "$parent_pin" --canary "$root/generated-v1.safe.json" \
  --canary-sha256 "$canary_pin" --output "$root/aggregate-v1.safe.json"

#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --qos=uf-dsi
#SBATCH --cpus-per-task=2
#SBATCH --mem=5G
#SBATCH --time=00:05:00
#SBATCH --job-name=kam-e426-finqa-blend-blind

set -euo pipefail
umask 077
root=$1
pin=$2
selected=$3
parent=/blue/uf-dsi/rvalle1/kam_e424_finqa_rank_20261202_v1
cd "$root/stage-v1"
printf '%s  E426_STAGE.sha256\n' "$pin" | sha256sum -c --quiet
sha256sum -c --quiet E426_STAGE.sha256
module load pytorch/2.8.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec python -B blend_e426.py rank --stage-sha256 "$pin" --output "$root/blind-rank-v1" \
 --selection "$root/selection-v1/selection.safe.json" --selection-sha256 "$selected" \
 --dev-bundle "$parent/bundles/dev" --dev-token-receipt-sha256 3b5c59254df59aa10134b389c454c0395318c6e25ebd049d9847beb84ec86fa2 \
 --dev-encoding-sha256 22d7ce30bd6bc78d35575b6c3bc4827b44d940e3276483f747a24401cd79b959 \
 --dev-lexical-dir "$root/lexical/dev" --dev-lexical-sha256 322c24c60fcefeb7495238c8e95403dd6ddfcc0ccb747918fc98901ad2fbc158

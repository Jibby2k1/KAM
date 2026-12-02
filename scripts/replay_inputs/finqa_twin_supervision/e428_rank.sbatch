#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:08:00
#SBATCH --job-name=kam-e428-finqa-twin-rank

set -euo pipefail
umask 077
root=$1
pin=$2
selected=$3
parent=/blue/uf-dsi/rvalle1/kam_e424_finqa_rank_20261202_v1
cd "$root/driver-v1"
printf '%s  E428_DRIVER.sha256\n' "$pin" | sha256sum -c --quiet
sha256sum -c --quiet E428_DRIVER.sha256
module load pytorch/2.8.0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec python -B rank_e428.py --driver-sha256 "$pin" --device cuda --output "$root/blind-rank-v1" \
 --selection-dir "$root/selection-v1" --selection-sha256 "$selected" --dev-bundle "$parent/bundles/dev" \
 --dev-token-receipt-sha256 3b5c59254df59aa10134b389c454c0395318c6e25ebd049d9847beb84ec86fa2 \
 --dev-encoding-sha256 22d7ce30bd6bc78d35575b6c3bc4827b44d940e3276483f747a24401cd79b959

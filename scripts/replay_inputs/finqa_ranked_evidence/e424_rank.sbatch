#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=00:08:00
#SBATCH --job-name=kam-e424-finqa-blind-rank

set -euo pipefail
umask 077
root=$1
stage=$2
selection=$3
cd "$root/stage-v1"
printf '%s  E424_STAGE.sha256\n' "$stage" | sha256sum -c --quiet
sha256sum -c --quiet E424_STAGE.sha256
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python -B rank_finqa_e424.py --stage-sha256 "$stage" --selection-dir "$root/selection-v1" \
    --selection-sha256 "$selection" --dev-bundle "$root/bundles/dev" \
    --dev-token-receipt-sha256 3b5c59254df59aa10134b389c454c0395318c6e25ebd049d9847beb84ec86fa2 \
    --dev-encoding-sha256 22d7ce30bd6bc78d35575b6c3bc4827b44d940e3276483f747a24401cd79b959 \
    --output "$root/blind-rank-v1" --device cuda

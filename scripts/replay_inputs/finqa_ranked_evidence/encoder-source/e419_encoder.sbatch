#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:12:00
#SBATCH --job-name=kam-e419-finqa-blind-e5

set -euo pipefail
umask 077
root=$1
stage_sha=$2
role=$3
token_safe=$4
cd "$root/stage-v2"
printf '%s  E419_STAGE.sha256\n' "$stage_sha" | sha256sum -c --quiet
sha256sum -c --quiet E419_STAGE.sha256
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
assets=/blue/bala1s/rvalle1/kam_nonlinear_natural/assets/encoder
exec python -B embed_finqa_e5.py --assets "$assets" --tokens "$root/$role/blind/tokens.private.npz"   --receipt "$root/$role/blind/token-receipt.safe.json" --receipt-sha256 "$token_safe"   --output "$root/$role/features-v1" --device cuda

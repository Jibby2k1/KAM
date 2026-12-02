#!/usr/bin/env bash
#SBATCH --job-name=kam-e466-blind-e5
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
set -euo pipefail
umask 077
root=$1
pin=f058ab15912d5ba448e9dfeea9a056a514a5c5728a746e4d96d1f44e8d439779
cd "$root/encoder"
sha256sum -c --quiet "$root/ENCODER.sha256"
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
assets=/blue/bala1s/rvalle1/kam_nonlinear_natural/assets/encoder
exec python -B embed_finqa_e5.py --assets "$assets" --tokens "$root/tokens/tokens.private.npz" \
 --receipt "$root/tokens/token-receipt.safe.json" --receipt-sha256 "$pin" --output "$root/encoded-v1" --device cuda

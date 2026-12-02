#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=00:12:00
set -euo pipefail
umask 077
root=$1
lane=$2
case "$lane" in
 train) roles=(fit tuning) ;;
 held) roles=(official-development official-test) ;;
 *) exit 2 ;;
esac
cd "$root/compute-v1/e419"
sha256sum -c --quiet "$root/compute-v1/ENCODER.sha256"
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
assets=/blue/bala1s/rvalle1/kam_nonlinear_natural/assets/encoder
for role in "${roles[@]}"; do
  dir="$root/compute-v1/roles/$role"
  pin=$(sha256sum "$dir/tokens/token-receipt.safe.json" | cut -d' ' -f1)
  python -B embed_finqa_e5.py --assets "$assets" --tokens "$dir/tokens/tokens.private.npz" \
    --receipt "$dir/tokens/token-receipt.safe.json" --receipt-sha256 "$pin" --output "$dir/features" --device cuda
done

#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --job-name=kam-e210-generated-canary
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:05:00
set -euo pipefail
umask 077
stage=$1
model=$2
cd "$stage"
test "$(sha256sum signed_zero_diagnostic.py | cut -d' ' -f1)" = 5368b2419cc5e3681e4f62958da3bb304544c7deacba9bef9112603cff364287
sha256sum -c E210_STAGE.sha256 --quiet
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$stage:$model:$model/runtime:$model/repo/scripts:$model/repo"
export TRITON_CACHE_DIR="$stage/triton-cache-${SLURM_JOB_ID:?}"
exec python -B signed_zero_diagnostic.py --output "$stage/canary-$SLURM_JOB_ID.json"

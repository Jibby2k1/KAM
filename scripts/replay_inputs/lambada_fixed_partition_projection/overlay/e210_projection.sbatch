#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --job-name=kam-e210-split-projection
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:15:00
set -euo pipefail
umask 077
stage=$1
model=$2
lock=$3
protocol=$4
fixture=$5
cd "$stage"
test "$(sha256sum E210_STAGE.sha256 | cut -d' ' -f1)" = "$lock"
sha256sum -c E210_STAGE.sha256 --quiet
sha256sum -c E207_STAGE.sha256 --quiet
sha256sum -c E192_STAGE.sha256 --quiet
sha256sum -c INHERITED_E186.sha256 --quiet
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$stage:$model:$model/runtime:$model/repo/scripts:$model/repo"
export TRITON_CACHE_DIR="$stage/triton-cache-${SLURM_JOB_ID:?}"
mkdir -m 700 "$TRITON_CACHE_DIR"
exec python -B run_split_projection.py --model-root "$model" --work "$stage/run-$SLURM_JOB_ID" --protocol "$protocol" --cpu-fixture "$fixture"

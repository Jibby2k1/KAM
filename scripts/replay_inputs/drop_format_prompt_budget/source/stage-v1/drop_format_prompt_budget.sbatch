#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --job-name=kam-drop-format-budget
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=01:00:00
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
model=$(cd "$2" && pwd)
cd "$stage"
sha256sum -c SHA256SUMS
test ! -e gold.json
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$stage:$model:$model/runtime:$model/repo/scripts:$model/repo"
work="$stage/run-${SLURM_JOB_ID:?}"
mkdir -m 700 "$work"
exec python -B runner.py --model-root "$model" --work "$work"

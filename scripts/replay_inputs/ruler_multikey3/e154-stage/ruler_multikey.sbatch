#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --job-name=kam-ruler-multikey
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=01:00:00
#SBATCH --chdir=/blue/bala1s/rvalle1/kam_ruler_multikey_dec01_v1
#SBATCH --output=slurm-%j.out
set -euo pipefail
umask 077
module load pytorch/2.8.0
base=/blue/bala1s/rvalle1
stage="$base/kam_ruler_multikey_dec01_v1"
model="$base/kam_llama3_factorial_v1"
test "$PWD" -ef "$stage"
sha256sum -c SOURCES.sha256
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$stage:$model:$model/runtime:$model/repo/scripts:$model/repo"
work="$stage/run-${SLURM_JOB_ID:?}"
mkdir -m 700 "$work"
exec python -B runner.py --work "$work" --blind "$stage/blind" --model-root "$model"

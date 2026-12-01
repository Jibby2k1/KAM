#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --job-name=kam-e182-compact-keys
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:22:00
set -euo pipefail
umask 077
stage=$1
model=$2
held=$3
design=$4
fixture=$5
cd "$stage"
sha256sum -c SOURCES.sha256 --quiet
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$stage:$model:$model/runtime:$model/repo/scripts:$model/repo"
exec python -B run_compaction.py --model-root "$model" --work "$stage/run-${SLURM_JOB_ID:?}" \
   --held "$held" --design "$design" --fixture "$fixture"

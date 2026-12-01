#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --job-name=kam-e170-lambada-live
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=01:00:00
set -euo pipefail
umask 077
stage=$(cd "${1:?E170 source stage directory required}" && pwd)
model=$(cd "${2:?registered E164 Llama directory required}" && pwd)
archive=$(cd "${3:?original PG19 scale artifacts directory required}" && pwd)
held="${4:?absolute already sealed E164 token wire required}"
cd "$stage"
sha256sum -c SOURCES.sha256
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$stage:$model:$model/runtime:$model/repo/scripts:$model/repo"
exec python -B runner.py --model-root "$model" --artifact-root "$archive" \
  --work "$stage/run-${SLURM_JOB_ID:?}" --public "$stage/source-receipt.json" --held "$held"

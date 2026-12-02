#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --array=0-6%2
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:20:00
#SBATCH --job-name=kam-boolq-frozen-e380
set -euo pipefail
umask 077
root=$1
stage_sha=$2
receipt_sha=$3
cd "$root/stage-v1"
printf '%s  E380_STAGE.sha256\n' "$stage_sha" | sha256sum -c --quiet
sha256sum -c --quiet E380_STAGE.sha256
sha256sum -c --quiet E380_SOURCE.sha256
module load pytorch/2.8.0
shared=/blue/uf-dsi/rvalle1
e361="$shared/kam_e361_dream_dialogue_20261202_v1/compute-stage-v1"
e350="$shared/kam_e350_social_iqa_dev_20261202_v1/stage-v1"
e346="$shared/kam_e346_piqa_dev_20261202_v1/stage-v1"
e334="$shared/kam_e334_quartz_dev_20261202_v1/stage-v1"
e314="$shared/kam_e314_ropes_dev_20261202_v1/stage-v2"
model=/blue/bala1s/rvalle1/kam_llama3_factorial_v1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$e314/engine:$model:$model/runtime:$model/repo/scripts:$model/repo"
exec python -B read_e380.py --e361 "$e361" --e350 "$e350" --e346 "$e346" --e334 "$e334" --e314 "$e314" \
  --model "$model" --blind "$root/blind" --results "$root/results-v1" \
  --stage-sha256 "$stage_sha" --receipt-sha256 "$receipt_sha" --slot "$SLURM_ARRAY_TASK_ID"

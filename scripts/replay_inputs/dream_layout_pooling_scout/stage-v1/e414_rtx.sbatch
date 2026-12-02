#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --array=0,2%2
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:12:00
#SBATCH --job-name=kam-dream-e414-layout-scout
set -euo pipefail
umask 077
root=$1
stage_sha=$2
cd "$root/stage-v1"
printf '%s  E414_STAGE.sha256\n' "$stage_sha" | sha256sum -c --quiet
sha256sum -c --quiet E414_STAGE.sha256
module load pytorch/2.8.0
shared=/blue/uf-dsi/rvalle1
dream="$shared/kam_e361_dream_dialogue_20261202_v1"
e401="$shared/kam_e401_dream_peer_20261202_v1"
e384="$shared/kam_e384_dream_staged_20261202_v1"
e405="$shared/kam_e405_dream_mask_family_20261202_v1"
e413="$shared/kam_e413_dream_pool_20261202_v1"
e350="$shared/kam_e350_social_iqa_dev_20261202_v1/stage-v1"
e346="$shared/kam_e346_piqa_dev_20261202_v1/stage-v1"
e334="$shared/kam_e334_quartz_dev_20261202_v1/stage-v1"
e314="$shared/kam_e314_ropes_dev_20261202_v1/stage-v2"
model=/blue/bala1s/rvalle1/kam_llama3_factorial_v1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$e314/engine:$model:$model/runtime:$model/repo/scripts:$model/repo"
exec python -B run_e414.py --e405-stage "$e405/stage-v1" --e384-stage "$e384/stage-v1"   --e401-terminal "$e401/result-v1/slot-0.safe.json" --e361 "$dream/compute-stage-v1"   --e350 "$e350" --e346 "$e346" --e334 "$e334" --e314 "$e314" --model "$model"   --blind "$dream/blind-letters-v1" --old-results "$dream/results-letters-v1"   --source-qualification "$dream/qualification-letters-v1.safe.json" --e414-sha256 "$stage_sha"   --slot "$SLURM_ARRAY_TASK_ID" --policy "$e384/policy-constants-v1.json" --policy-source "$e384/policy-stage-v1"   --reference-source "$e384/e371-reference-source-v1" --e413 "$e413/census.safe.json"   --e405-terminal "$e405/result-v1/slot-$SLURM_ARRAY_TASK_ID.safe.json"   --output "$root/result-v1/slot-$SLURM_ARRAY_TASK_ID.safe.json"

#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:20:00
#SBATCH --array=0-6%2
#SBATCH --job-name=kam-siqa-e350-reader
set -euo pipefail
umask 077
root=$(cd "$1" && pwd)
digest=$2
cd "$root/stage-v1"
printf '%s  E350_READER.sha256\n' "$digest" | sha256sum -c --quiet
sha256sum -c --quiet E350_READER.sha256
module load pytorch/2.8.0
shared=/blue/uf-dsi/rvalle1
piqa="$shared/kam_e346_piqa_dev_20261202_v1/stage-v1"
e334="$shared/kam_e334_quartz_dev_20261202_v1/stage-v1"
e314="$shared/kam_e314_ropes_dev_20261202_v1/stage-v2"
model=/blue/bala1s/rvalle1/kam_llama3_factorial_v1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$e314/engine:$model:$model/runtime:$model/repo/scripts:$model/repo"
exec python -B read_e350.py --piqa "$piqa" --e334 "$e334" --e314 "$e314" --model "$model" \
   --blind "$root/owner-blind-v1" --work "$root/results-v1" --slot "$SLURM_ARRAY_TASK_ID"

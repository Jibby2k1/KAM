#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --job-name=kam-e663-weighted-midpoint
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:40:00
set -euo pipefail
umask 077
if printenv SLURM_ARRAY_TASK_ID >/dev/null; then exit 65; fi
stage=$1
pin=$2
mask_source=$3
aux_source=$4
original_parent=$5
model=$6
shift 6
cd "$stage"
printf '%s  E663_STAGE.sha256\n' "$pin" | sha256sum -c --quiet
sha256sum -c --quiet E663_STAGE.sha256
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$stage/source:$aux_source:$original_parent:$model:$model/runtime:$model/repo/scripts:$model/repo"
exec python -B source/run_e663.py --stage-sha256 "$pin" --e568-source "$mask_source" --e500 "$aux_source" \
  --parent "$original_parent" --model "$model" "$@"

#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --job-name=kam-expert-backward
#SBATCH --output=logs/expert-backward-%A_%a.out
#SBATCH --error=logs/expert-backward-%A_%a.err

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_expert_backward_dec01_v1"
cd "$stage"
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$stage:$stage/scripts"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
runner=scripts/profile_kam_expert_backward.py
prior="$stage/source-train-launch-manifest.json"
if [[ "${1:-fit}" == smoke ]]; then
  export CUDA_VISIBLE_DEVICES=""
  python -B "$runner" smoke "$stage" --prior "$prior" --precision highest
  exec python -B "$runner" smoke "$stage" --prior "$prior" --precision high
fi
seeds=(917591 917593 917611)
precisions=(highest high)
arms=(advanced index_select scatter_mm T1 advanced_repeat)
index="${SLURM_ARRAY_TASK_ID:?}"
if (( index < 0 || index >= ${#seeds[@]} * ${#precisions[@]} )); then
  printf 'Unexpected task index %s\n' "$index" >&2
  exit 2
fi
seed="${seeds[index%3]}"
precision="${precisions[index/3]}"
if (( index % 3 == 0 )); then
  python -B "$runner" smoke "$stage" --prior "$prior" --device cuda --precision "$precision" --micro
fi
for j in "${!arms[@]}"; do
  arm="${arms[(index+j)%${#arms[@]}]}"
  python -B "$runner" fit "$stage" --prior "$prior" --seed "$seed" --precision "$precision" --arm "$arm"
done

#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --job-name=kam-expert-fit-recovery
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
index="${SLURM_ARRAY_TASK_ID:?}"
case "$index" in
    0) precision=highest ;;
    3) precision=high ;;
    *) printf 'Recovery was registered for tasks 0 and 3\n' >&2; exit 2 ;;
esac
runner=scripts/profile_kam_expert_backward.py
prior="$stage/source-train-launch-manifest.json"
arms=(advanced index_select scatter_mm T1 advanced_repeat)

# Validate CUDA values and both gradients in eager mode. The optional operator
# timer runs in a separate process and cannot affect these training fits.
python -B "$runner" smoke "$stage" --prior "$prior" --device cuda --precision "$precision"
for j in "${!arms[@]}"; do
    arm="${arms[(index+j)%${#arms[@]}]}"
    python -B "$runner" fit "$stage" --prior "$prior" --seed 917591 --precision "$precision" --arm "$arm"
done

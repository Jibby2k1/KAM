#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=34G
set -euo pipefail
module load pytorch/2.8.0
root="${KAM_HPG_ROOT:?}"
work="$root/kam_binding_pointwise_nov30_v1"
binding="$root/kam_evidence_binding_nov30_v1"
model="$root/kam_llama3_factorial_v1"
language="$root/kam_binding_language_shift_nov30_v1"
layout="$root/kam_binding_prompt_layout_nov30_v1"
contextual="$root/kam_binding_contextual_nov30_v1"
cd "$work"
export PYTHONPATH="$work:$layout:$contextual:$language:$binding/scripts:$model:$model/runtime:$model/repo/scripts:$model/repo"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
corpora=(hotpot twowiki)
exec python -B eval_kam_binding_pointwise.py run "$work" "$model" "${corpora[${SLURM_ARRAY_TASK_ID:?}]}"

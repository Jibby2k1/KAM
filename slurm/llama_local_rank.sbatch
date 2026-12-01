#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=26G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_llama_local_rank_dec01_v1"
mixer_owner="$root/kam_llama_local_mixer_nov30_v1"
parent="$root/kam_llama_learning_dynamics_nov30_v1"
history="$root/kam_llama_live_history_nov30_v1"
readers="$root/kam_llama_support_layers_nov30_v1"
holdout="$root/kam_fixed_support_ablation_nov30_v1"
wiki="$root/kam_wikitext103_full_nov30_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$mixer_owner:$history:$parent:$wiki:$root/kam_live_token_factorial_nov28_v1:$qasper:$qasper/control:$PYTHONPATH"
exec python -B audit_kam_llama_local_rank.py run "$stage" --original "$model" --previous "$mixer_owner" --history "$history" \
  --readers "$readers" --holdout "$holdout" --index "${SLURM_ARRAY_TASK_ID:?}"

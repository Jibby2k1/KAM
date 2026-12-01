#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=26G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_llama_gradient_interaction_nov30_v1"
parent="$root/kam_llama_learning_dynamics_nov30_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$parent:$root/kam_wikitext103_full_nov30_v1:$qasper:$qasper/control:$PYTHONPATH"
exec python -B audit_kam_llama_gradient_interference.py run "$stage" "$model" --parent "$parent" --index "${SLURM_ARRAY_TASK_ID:?}"

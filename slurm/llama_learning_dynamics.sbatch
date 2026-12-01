#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=30G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_llama_learning_dynamics_nov30_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$root/kam_wikitext103_full_nov30_v1:$root/kam_live_token_factorial_nov28_v1:$qasper:$qasper/control:$PYTHONPATH"
exec python -B audit_kam_llama_learning_dynamics.py run "$stage" "$model" --index "${SLURM_ARRAY_TASK_ID:?}"

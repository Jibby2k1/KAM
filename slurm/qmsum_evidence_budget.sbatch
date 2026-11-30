#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G

set -euo pipefail
work="${KAM_HPG_ROOT:?}/kam_qmsum_annotated_budget_nov30_v1"
qasper="$KAM_HPG_ROOT/kam_qasper_sufficiency_nov29_v1"
cd "$work"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$work:$KAM_HPG_ROOT/kam_qasper_static_l4_nov30_v1:$qasper:$qasper/control:$PYTHONPATH"
phase=()
if [[ ${1:-} == pilot ]]; then
    phase=(--pilot)
fi
exec python -B eval_kam_qmsum_evidence_budget.py run "$work" "$model" "$base/kam_live_token_factorial_nov28_v1" "$prior" --shard "${SLURM_ARRAY_TASK_ID:-0}" "${phase[@]}"

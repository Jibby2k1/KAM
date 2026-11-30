#!/usr/bin/env bash
#SBATCH --cpus-per-task=5
#SBATCH --mem=23G
set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_fixed_support_pruning_nov30_v1"
fit="$root/kam_fixed_support_temperature_nov30_v1"
parent="$root/kam_fixed_support_ablation_nov30_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$parent:$root/kam_wikitext103_full_nov30_v1:$root/kam_live_token_factorial_nov28_v1:$qasper:$qasper/control:$PYTHONPATH"
phase=${1:?}
if [[ "$phase" == choose ]]; then
    exec python -B prune_kam_fixed_support_bank.py choose "$stage"
fi
exec python -B prune_kam_fixed_support_bank.py "$phase" "$stage" "$fit" "$parent" "$model" "$root/kam_live_token_factorial_nov28_v1" "${SLURM_ARRAY_TASK_ID:?}"

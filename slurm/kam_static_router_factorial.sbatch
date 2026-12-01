#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=29G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="${KAM_STATIC_STAGE:-$root/kam_static_router_factorial_nov30_v1}"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$root/kam_fixed_support_ablation_nov30_v1:$root/kam_wikitext103_full_nov30_v1:$root/kam_live_token_factorial_nov28_v1:$qasper:$qasper/control:$PYTHONPATH"
exec python -B eval_kam_static_router_factorial.py run "$stage" "$model" "$root/kam_fixed_support_ablation_nov30_v1" "${SLURM_ARRAY_TASK_ID:?}"

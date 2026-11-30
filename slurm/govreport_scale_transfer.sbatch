#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=26G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
stage="$root/kam_govreport_scale_transfer_nov30_v1"
govreport="$root/kam_govreport_ppl_nov30_v1"
pgdir="$root/kam_live_selector_scale_nov30_v1"
live="$root/kam_live_token_factorial_nov28_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$govreport:$pgdir:$live:$root/kam_wikitext103_full_nov30_v1:$qasper:$qasper/control:$PYTHONPATH"
if [[ "${1:?}" == pilot ]]; then
    exec python -B eval_kam_govreport_scale_transfer.py run "$stage" "$govreport" "$pgdir/pg19" "$model" "$live" 1 --pilot
fi
exec python -B eval_kam_govreport_scale_transfer.py run "$stage" "$govreport" "$pgdir/pg19" "$model" "$live" "${SLURM_ARRAY_TASK_ID:?}"

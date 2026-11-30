#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
work="$root/kam_wikitext103_full_nov30_v1"
model="$root/kam_llama3_factorial_v1"
live="$root/kam_live_token_factorial_nov28_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
cd "$work"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$work:$live:$qasper:$qasper/control:$PYTHONPATH"
if [[ ${1:-} == pilot ]]; then
    exec python -B eval_kam_wikitext_full.py run "$work" "$model" "$live" --pilot
fi
exec python -B eval_kam_wikitext_full.py run "$work" "$model" "$live" --index "${SLURM_ARRAY_TASK_ID:?}"

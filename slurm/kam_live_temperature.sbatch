#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
work="$root/kam_live_temperature_nov30_v1"
configuration=()
if [[ ${2:-} == fp16 ]]; then
    work="$root/kam_live_temperature_fp16_nov30_v1"
    configuration+=(--fp16-qkv)
fi
qasper="$root/kam_qasper_sufficiency_nov29_v1"
old="$root/kam_live_token_factorial_nov28_v1"
scale="$root/kam_live_selector_scale_nov30_v1"
wiki="$root/kam_wikitext103_full_nov30_v1"
cd "$work"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$work:$scale:$old:$qasper:$qasper/control:$PYTHONPATH"
seeds=(731201 731211 731221)
exec python -B eval_kam_live_temperature.py "${1:?}" "$work" "$scale/pg19" "$model" "$old" "$wiki" "${seeds[${SLURM_ARRAY_TASK_ID:-0}]}" "${configuration[@]}"

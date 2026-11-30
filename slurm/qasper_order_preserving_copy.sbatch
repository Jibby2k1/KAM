#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G

set -euo pipefail
work="${KAM_HPG_ROOT:?}/kam_qasper_order_preserving_copy_nov30_v1"
move="$KAM_HPG_ROOT/kam_qasper_blind_layout_nov30_v1"
original="$KAM_HPG_ROOT/kam_qasper_open_answer_nov29_v1"
qasper="$KAM_HPG_ROOT/kam_qasper_sufficiency_nov29_v1"
cache="$KAM_HPG_ROOT/kam_qasper_static_l4_nov30_v1"
squad="$KAM_HPG_ROOT/kam_squad_length_transfer_nov29_v1"
cd "$work"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$work:$move:$cache:$squad:$qasper:$qasper/control:$PYTHONPATH"
seeds=(731201 731211 731221)
i=${SLURM_ARRAY_TASK_ID:?}
exec python -B eval_kam_qasper_order_preserving_copy.py run "$work" "$move" "$original" "$qasper" "$model" "$base/kam_live_token_factorial_nov28_v1" "$prior" --seed "${seeds[i/12]}" --shard "$((i%12))"

#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G

set -euo pipefail
work="${KAM_HPG_ROOT:?}/kam_progressive_mass_nov30_v1"
original="$KAM_HPG_ROOT/kam_qasper_open_answer_nov29_v1"
native="$KAM_HPG_ROOT/kam_nq_native_blind_relocation_nov30_v1"
qasper="$KAM_HPG_ROOT/kam_qasper_sufficiency_nov29_v1"
cd "$work"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$work:$qasper:$qasper/control:$PYTHONPATH"
corpora=(qasper natural-questions)
seeds=(731201 731211 731221)
i=${SLURM_ARRAY_TASK_ID:?}
exec python -B audit_kam_progressive_mass.py run "$work" "$original" "$native" "$qasper" "$model" \
    "$base/kam_live_token_factorial_nov28_v1" "$prior" "${corpora[i/3]}" "${seeds[i%3]}"

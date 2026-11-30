#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=50G

set -euo pipefail
work="${KAM_HPG_ROOT:?}/kam_evidence_direct_access_nov30_v1"
qasper="$KAM_HPG_ROOT/kam_qasper_sufficiency_nov29_v1"
nq="$KAM_HPG_ROOT/kam_nq_wide_probe_nov30_v1"
squad="$KAM_HPG_ROOT/kam_squad_length_transfer_nov29_v1"
matched="$KAM_HPG_ROOT/kam_matched_layer_windows_nov30_v1"
cd "$work"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$work:$matched:$squad:$nq:$qasper:$qasper/control:$PYTHONPATH"
corpora=(qasper natural-questions)
seeds=(731201 731211 731221)
i=${SLURM_ARRAY_TASK_ID:?}
exec python -B eval_kam_evidence_direct_access.py run "$work" "$qasper" "$nq" "$model" \
    "$base/kam_live_token_factorial_nov28_v1" "$prior" "${corpora[i/3]}" "${seeds[i%3]}"

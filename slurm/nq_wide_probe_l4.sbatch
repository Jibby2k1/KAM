#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G

set -euo pipefail
qasper="$KAM_HPG_ROOT/kam_qasper_sufficiency_nov29_v1"
runtime="$KAM_HPG_ROOT/kam_qasper_static_l4_nov30_v1"
squad="$KAM_HPG_ROOT/kam_squad_length_transfer_nov29_v1"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$work:$runtime:$squad:$qasper:$qasper/control:$PYTHONPATH"
seeds=(731201 731211 731221)
exec python -B eval_kam_nq_evidence_edits.py run "$work" "$model" "$base/kam_live_token_factorial_nov28_v1" "$prior" "${seeds[SLURM_ARRAY_TASK_ID]}" --device 'NVIDIA L4'

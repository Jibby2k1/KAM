#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=50G

set -euo pipefail
work="${KAM_HPG_ROOT:?}/kam_multilayer_evidence_probe_nov30_v1"
qasper="$KAM_HPG_ROOT/kam_qasper_sufficiency_nov29_v1"
nq="$KAM_HPG_ROOT/kam_nq_wide_probe_nov30_v1"
squad="$KAM_HPG_ROOT/kam_squad_length_transfer_nov29_v1"
cd "$work"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$work:$squad:$nq:$qasper:$qasper/control:$PYTHONPATH"
seeds=(731201 731211 731221)
phase="${1:?Specify fit, qasper, or natural-questions}"
exec python -B eval_kam_multilayer_evidence_probe.py run "$work" "$qasper" "$nq" "$model" "$base/kam_live_token_factorial_nov28_v1" "$prior" "${seeds[SLURM_ARRAY_TASK_ID]}" "$phase"

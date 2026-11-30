#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=24G
#SBATCH --time=00:12:00
set -euo pipefail
root="${KAM_HPG_ROOT:?}"
work="$root/kam_explain_meetsum_nov30_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
binding="$root/kam_evidence_binding_nov30_v1"
cd "$work"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$work:$root/kam_qmsum_annotated_budget_nov30_v1:$root/kam_qmsum_aspect_coverage_nov30_v1:$root/kam_scifact_verification_nov30_v1:$binding/scripts:$root/kam_qasper_static_l4_nov30_v1:$qasper:$qasper/control:$PYTHONPATH"
part="${1:?}"
exec python -B kam_explain_meetsum_selection.py features "$work" "$model" "$root/kam_nonlinear_natural/assets" "$binding" --part "$part"

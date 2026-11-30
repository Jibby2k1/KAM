#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=22G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
work="$root/kam_qmsum_aspect_coverage_nov30_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
binding="$root/kam_evidence_binding_nov30_v1"
cd "$work"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$work:$root/kam_scifact_verification_nov30_v1:$binding/scripts:$root/kam_qasper_static_l4_nov30_v1:$qasper:$qasper/control:$PYTHONPATH"
phase=${1:?}
if [[ "$phase" == freeze ]]; then
    python -B eval_kam_qmsum_aspect_selection.py freeze "$work" "$model" "$root/kam_nonlinear_natural/assets" "$binding"
    for arm in head-tail bm25 dense-additive dense-coverage oracle; do
        ln -s ../metrics.py "$arm/metrics.py"
        ln -s ../rouge-1.0.1-py3-none-any.whl "$arm/rouge-1.0.1-py3-none-any.whl"
    done
    exit 0
fi
trial=()
if [[ "$phase" == pilot ]]; then
    trial=(--pilot)
fi
exec python -B eval_kam_qmsum_aspect_selection.py test "$work" "$model" "$base/kam_live_token_factorial_nov28_v1" "$prior" --shard "${SLURM_ARRAY_TASK_ID:-0}" "${trial[@]}"

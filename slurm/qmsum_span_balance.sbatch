#!/usr/bin/env bash
#SBATCH --cpus-per-task=5
#SBATCH --mem=24G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
work="$root/kam_qmsum_span_balance_nov30_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
binding="$root/kam_evidence_binding_nov30_v1"
cd "$work"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$work:$root/kam_qmsum_aspect_coverage_nov30_v1:$root/kam_scifact_verification_nov30_v1:$binding/scripts:$root/kam_qasper_static_l4_nov30_v1:$qasper:$qasper/control:$PYTHONPATH"
phase=${1:?}
case "$phase" in
    features)
        exec python -B kam_qmsum_span_balance.py features "$work" "$model" "$root/kam_nonlinear_natural/assets" "$binding"
        ;;
    fit)
        export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
        exec python -B kam_qmsum_span_balance.py fit "$work"
        ;;
    test)
        exec python -B kam_qmsum_span_balance.py test "$work" "$work/span-test-summary.json"
        ;;
esac

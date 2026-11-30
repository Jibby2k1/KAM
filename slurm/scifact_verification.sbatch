#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=22G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
binding="$root/kam_evidence_binding_nov30_v1"
work="$root/kam_scifact_verification_nov30_v1"
cd "$work"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$work:$qasper:$qasper/control:$binding/scripts:$PYTHONPATH"
if [[ ${1:-} == freeze ]]; then
    exec python -B eval_kam_scifact_verification.py retrieval "$work" "$model" "$root/kam_nonlinear_natural/assets" "$binding"
fi
i=${SLURM_ARRAY_TASK_ID:?}
exec python -B eval_kam_scifact_verification.py reader "$work" "$model" --index "$((i/3))" --shard "$((i%3))"

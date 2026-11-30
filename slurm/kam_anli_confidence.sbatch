#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
work="$root/kam_anli_confidence_nov30_v1"
reader="$root/kam_anli_nov30_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
binding="$root/kam_evidence_binding_nov30_v1"
cd "$work"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$work:$reader:$root/kam_scifact_verification_nov30_v1:$qasper:$qasper/control:$binding/scripts:$PYTHONPATH"
exec python -B "$reader/eval_kam_anli.py" score "$work" "$model" "${SLURM_ARRAY_TASK_ID:?}"

#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=22G
set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_hellaswag_nov30_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$root/kam_scifact_verification_nov30_v1:$qasper:$qasper/control:$PYTHONPATH"
exec python -B eval_kam_hellaswag.py run "$stage" "$model" "${SLURM_ARRAY_TASK_ID:?}"

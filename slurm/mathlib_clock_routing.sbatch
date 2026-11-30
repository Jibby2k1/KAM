#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:30:00
set -euo pipefail
root="${KAM_HPG_ROOT:?}"
work="$root/kam_mathlib_typed_clock_nov30_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
cd "$work"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$work:$root/kam_scifact_verification_nov30_v1:$qasper:$qasper/control:$PYTHONPATH"
exec python -B eval_kam_mathlib_clock_routing.py evaluate "$work" "$model" "$root/kam_wikitext103_full_nov30_v1" --index "${SLURM_ARRAY_TASK_ID:?}"

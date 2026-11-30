#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
work="$root/kam_mathlib_clock_nov30_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
cd "$work"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$work:$root/kam_scifact_verification_nov30_v1:$qasper:$qasper/control:$PYTHONPATH"
i=${SLURM_ARRAY_TASK_ID:?}
exec python -B eval_kam_mathlib_clock.py evaluate "$work" "$model" "$root/kam_wikitext103_full_nov30_v1" --index "$((i/2))" --shard "$((i%2))"

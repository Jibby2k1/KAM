#!/usr/bin/env bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G

set -euo pipefail
work="${KAM_HPG_ROOT:?}/kam_qasper_shape_matched_cache_nov30_v1"
qasper="$KAM_HPG_ROOT/kam_qasper_sufficiency_nov29_v1"
cache="$KAM_HPG_ROOT/kam_qasper_static_l4_nov30_v1"
cd "$work"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$work:$cache:$qasper:$qasper/control:$PYTHONPATH"
exec python -B eval_kam_shape_matched_cache.py "$work" "$qasper" "$model" "$base/kam_live_token_factorial_nov28_v1" "$prior" "${SLURM_ARRAY_TASK_ID:?}" --rows "${KAM_PROJ_ROWS:-4}"

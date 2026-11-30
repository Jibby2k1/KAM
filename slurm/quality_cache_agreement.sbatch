#!/usr/bin/env bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
work="$root/kam_quality_cache_agreement_nov30_v1"
four_run="$root/kam_quality_four_branch_nov30_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
binding="$root/kam_evidence_binding_nov30_v1"
cd "$work"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$work:$four_run:$root/kam_guarded_shared_kv_nov30_v1:$root/kam_shared_kv_partition_nov30_v1:$qasper:$qasper/control:$binding/scripts:$PYTHONPATH"
exec python -B benchmark_kam_quality_cache_agreement.py "${1:?}" "$work" "$model" "${2:?}" --shard "${SLURM_ARRAY_TASK_ID:-0}"

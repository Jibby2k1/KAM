#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_longbench_v2_cache_nov30_v1"
legacy="$root/kam_quality_cache_agreement_nov30_v1"
four_run="$root/kam_quality_four_branch_nov30_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
binding="$root/kam_evidence_binding_nov30_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$legacy:$four_run:$root/kam_guarded_shared_kv_nov30_v1:$root/kam_shared_kv_partition_nov30_v1:$qasper:$qasper/control:$binding/scripts:$PYTHONPATH"
exec python -B "$legacy/benchmark_kam_quality_cache_agreement.py" "${1:?}" "$stage" "$model" rtx6000 --shard "${SLURM_ARRAY_TASK_ID:-0}"

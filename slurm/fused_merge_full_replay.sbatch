#!/usr/bin/env bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G

set -euo pipefail
module load pytorch/2.8.0
root="${KAM_HPG_ROOT:?}"
work="$root/kam_fused_merge_full_replay_nov30_v1"
model="$root/kam_llama3_factorial_v1"
binding="$root/kam_evidence_binding_nov30_v1"
cd "$work"
export PYTHONPATH="$work:$root/kam_fused_partition_merge_nov30_v1:$root/kam_fused_fork_attention_nov30_v1:$root/kam_guarded_shared_kv_nov30_v1:$root/kam_shared_kv_partition_nov30_v1:$root/kam_shared_prefix_mirroring_nov30_v1:$model:$model/runtime:$model/repo/scripts:$model/repo:$binding/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
width=(4096 8192)
corpus=(musique hotpot)
i=${SLURM_ARRAY_TASK_ID:?}
exec python -B benchmark_kam_fused_merge_full_model.py run "$work" "$root/kam_guarded_shared_kv_nov30_v1" "$model" "${1:?GPU class}" "${width[i/2]}" "${corpus[i%2]}"

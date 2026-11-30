#!/usr/bin/env bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
set -euo pipefail
module load pytorch/2.8.0
root="${KAM_HPG_ROOT:?}"
work="$root/kam_guarded_shared_kv_nov30_v1"
model="$root/kam_llama3_factorial_v1"
binding="$root/kam_evidence_binding_nov30_v1"
dev="$root/kam_shared_kv_partition_nov30_v1"
cd "$work"
export PYTHONPATH="$work:$dev:$root/kam_long_sparse_nov28_v1:$model:$model/runtime:$model/repo/scripts:$model/repo:$binding/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mode=${1:?}
if [[ "$mode" == freeze ]]; then
    exec python -B benchmark_kam_guarded_shared_kv.py freeze "$work" "$model" "$dev" "$root/kam_long_sparse_nov28_v1/retrieval.json" "$root/kam_long_hotpot_transfer_nov28_v1/native.json"
fi
gpu=${2:?}
corpora=(musique hotpot)
width=(4096 8192)
i=${SLURM_ARRAY_TASK_ID:?}
exec python -B benchmark_kam_guarded_shared_kv.py run "$work" "$model" "${corpora[i/4]}" "$gpu" "${width[(i/2)%2]}" "$((i%2))"

#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c SOURCE.sha256
root=/blue/uf-dsi/rvalle1
export PYTHONPATH="$root/kam_wiki_aux_fit_v1.sGQxnoLC"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
module load pytorch/2.8.0
tape="$root/kam_wiki_recurrent_tape_v1.xAhvm0Gn/tape-private"
src="$root/kam_wiki_joint_source_v1.vnLWB3IM"
dev="$root/kam_wiki_neural_cache_v1.Sixty0Ij"
seeds=(881431 881449 881461)
score=(dot kam live_qk)
i="${SLURM_ARRAY_TASK_ID:-0}"
exec python -B joint.py "${2:?}" "$tape" "$src" "$dev" "$PWD/rows" "${seeds[i/3]}" "${score[i%3]}"

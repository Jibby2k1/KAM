#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c SOURCE.sha256
root=/blue/uf-dsi/rvalle1
train="$root/kam_wiki_aux_fit_v1.sGQxnoLC"
ordinary="$root/kam_wiki_ordinary_cache_v1.x4S0HhFX"
geometry="$root/kam_wiki_aux_geometry_v2.ZLLmfnTp"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$train:$ordinary:$geometry"
if [[ ${2:?} == prepare ]]; then
    export CUDA_VISIBLE_DEVICES=""
    exec "$root/venvs/kam/bin/python" -B prepare.py "$root/kam_wiki_recurrent_tape_v1.xAhvm0Gn/tape-private" "$ordinary" "$PWD"
fi
module load pytorch/2.8.0
seeds=(881431 881449 881461)
seed="${seeds[${SLURM_ARRAY_TASK_ID:?}]}"
exec python -B score.py "$PWD" "$train/rows" "$seed" "$seed.safe.json"

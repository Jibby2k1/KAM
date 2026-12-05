#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c SOURCE.sha256
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH=/blue/uf-dsi/rvalle1/kam_wiki_aux_fit_v1.sGQxnoLC
seeds=(881431 881449 881461)
seed="${seeds[SLURM_ARRAY_TASK_ID]}"
exec python -B state_geometry.py /blue/uf-dsi/rvalle1/kam_wiki_aux_held_v1.hi1MxdDV/held-private "$PYTHONPATH/rows" "$seed" "$seed.safe.json"

#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c SOURCE.sha256
root=/blue/uf-dsi/rvalle1
tape="$root/kam_wiki_recurrent_tape_v1.xAhvm0Gn/tape-private"
prior="$root/kam_wiki_ordinary_cache_v1.x4S0HhFX"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$prior"
if [[ "${2:?}" == train ]]; then
    exec "$root/venvs/kam/bin/python" -B prepare.py train "$tape" "$PWD" --part "${SLURM_ARRAY_TASK_ID:?}"
fi
exec "$root/venvs/kam/bin/python" -B prepare.py qualify "$tape" "$PWD" \
    --first /blue/bala1s/rvalle1/kam_general_long_v1/source \
    --candidate "$root/kam_e243_wt103_key_replication_20261202_v1/official-archive/train-00001-of-00002.parquet" \
    --root "$root" --lexical "$root/kam_wiki_aux_held_v1.hi1MxdDV/held-private" --ordinary "$prior"

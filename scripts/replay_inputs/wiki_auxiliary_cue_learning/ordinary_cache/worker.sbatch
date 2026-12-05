#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c SOURCE.sha256
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
root=/blue/uf-dsi/rvalle1
exec "$root/venvs/kam/bin/python" -B ordinary.py "$root/kam_wiki_recurrent_tape_v1.xAhvm0Gn/tape-private" \
    /blue/bala1s/rvalle1/kam_general_long_v1/source \
    "$root/kam_e243_wt103_key_replication_20261202_v1/official-archive/train-00001-of-00002.parquet" \
    "$root" "$root/kam_wiki_aux_held_v1.hi1MxdDV/held-private" "$PWD"

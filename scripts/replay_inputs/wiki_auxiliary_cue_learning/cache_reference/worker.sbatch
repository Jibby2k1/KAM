#!/usr/bin/env bash
set -euo pipefail
umask 077
stage="${1:?}"
cd "$stage"
sha256sum --quiet -c SOURCE.sha256
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
root=/blue/uf-dsi/rvalle1
exec "$root/venvs/kam/bin/python" -B cache_ref.py "$root/kam_wiki_recurrent_tape_v1.xAhvm0Gn/tape-private" \
    "$root/kam_wiki_recurrent_fit_v1.6nCFX63V/cues-private" "$root/kam_wiki_aux_held_v1.hi1MxdDV/held-private" "$stage/cache.safe.json"

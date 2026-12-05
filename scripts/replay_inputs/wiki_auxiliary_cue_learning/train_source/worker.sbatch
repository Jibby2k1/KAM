#!/usr/bin/env bash
set -euo pipefail
umask 077
stage="${1:?}"
tape="${2:?}"
cd "$stage"
sha256sum --quiet -c SOURCE.sha256
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
exec /blue/uf-dsi/rvalle1/venvs/kam/bin/python -B prepare.py "$tape" "$stage/cues-private"

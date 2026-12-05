#!/usr/bin/env bash
set -euo pipefail
umask 077
stage="${1:?}"
tape="${2:?}"
cd "$stage"
sha256sum --quiet -c TRAIN_CUES.sha256
sha256sum --quiet -c TAPE.sha256
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
exec /blue/uf-dsi/rvalle1/venvs/kam/bin/python -B train_cues.py "$tape" "$stage/train_cues.safe.json"

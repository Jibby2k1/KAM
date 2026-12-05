#!/usr/bin/env bash
set -euo pipefail
umask 077
stage="${1:?}"
tape="${2:?}"
cd "$stage"
sha256sum --quiet -c CPU_SOURCE.sha256
sha256sum --quiet -c TAPE.sha256
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
python=/blue/uf-dsi/rvalle1/venvs/kam/bin/python
"$python" -B cue_source.py "$tape" /blue/bala1s/rvalle1/kam_general_long_v1/source "$stage/cues-private"
"$python" -B count_model.py "$tape" "$stage/cues-private" "$stage/count.safe.json"

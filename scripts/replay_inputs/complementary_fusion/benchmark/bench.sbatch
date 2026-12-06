#!/usr/bin/env bash
set -euo pipefail
umask 077
prior=${1:?}
previous=${2:?}
learned=${3:?}
cd "${4:?}"
sha256sum --quiet -c BENCH.sha256
sha256sum --quiet -c SCORE.sha256
export PYTHONPATH="$PWD:$prior:$previous:$learned"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1
exec /blue/uf-dsi/rvalle1/venvs/kam/bin/python -B benchmark/evaluate.py "$prior" "$previous" "$learned" .

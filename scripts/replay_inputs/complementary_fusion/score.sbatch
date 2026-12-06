#!/usr/bin/env bash
set -euo pipefail
umask 077
prior=${1:?}
previous=${2:?}
learned=${3:?}
cd "${4:?}"
sha256sum --quiet -c STAGE.sha256
sha256sum --quiet -c FIT.sha256
sha256sum --quiet -c SCORE.sha256
export PYTHONPATH="$prior:$previous:$learned"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 CUBLAS_WORKSPACE_CONFIG=:4096:8
exec /blue/uf-dsi/rvalle1/venvs/kam/bin/python -B score_complement.py . "${5:?}"

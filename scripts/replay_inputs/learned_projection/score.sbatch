#!/usr/bin/env bash
set -euo pipefail
umask 077
prior=${1:?}
previous=${2:?}
cd "${3:?}"
sha256sum --quiet -c STAGE.sha256
sha256sum --quiet -c FIT.sha256
sha256sum --quiet -c SCORE.sha256
export PYTHONPATH="$prior:$previous"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1
exec /blue/uf-dsi/rvalle1/venvs/kam/bin/python -B learn_score.py "$prior" "$previous" . "${4:?}"

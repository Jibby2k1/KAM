#!/usr/bin/env bash
set -euo pipefail
umask 077
phase="${1:?}"
root="${2:?}"
record="${3:?}"
prior="${4:?}"
utility="${5:?}"
(cd "$record" && sha256sum --quiet -c INPUTS.sha256 && sha256sum --quiet -c SCORE.sha256)
(cd "$utility" && sha256sum --quiet -c UTILITY_FIT.sha256 && sha256sum --quiet -c UTILITY_AUDIT.sha256)
cd "$root"
sha256sum --quiet -c SOURCE_REGISTRATION.sha256
sha256sum --quiet -c TRANSFER_SCORE.sha256
export PYTHONPATH="$utility:$record" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec /blue/uf-dsi/rvalle1/venvs/kam/bin/python -B transfer_score.py "$phase" "$record" "$prior" "$utility" "$root"

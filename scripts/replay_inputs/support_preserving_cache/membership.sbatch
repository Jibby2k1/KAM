#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c SOURCE_AND_CODE.sha256
sha256sum --quiet -c MEMBERSHIP.sha256
module load pytorch/2.8.0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec python -B membership.py features run run/membership.json

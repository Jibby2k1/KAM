#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
module load pytorch/2.8.0
export PYTHONPATH="${2:?}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum --quiet -c TEST_LOCK.sha256
python -B score_joint.py "${3:?}" fit count-fit.json result.json
python -B score_joint.py "${3:?}" fit count-fit.json result-repeat.json
cmp result.json result-repeat.json
sha256sum result.json > test-replay.txt

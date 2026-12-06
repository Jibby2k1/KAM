#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c SOURCE_AND_CODE.sha256
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python=/blue/uf-dsi/rvalle1/venvs/kam/bin/python
if [[ "$3" == held ]]; then
    g++ -std=c++17 -O2 -Wall -Wextra -Werror source/exact_audit.cpp -o exact_audit
    export PYTHONPATH="$PWD"
    "$python" -B source/build_transfer.py source "$2/tape" held_tape ./exact_audit
fi
exec "$python" -B strong_features.py "$2/tape" held_tape "$2/run/count-fit.json" features "$3"

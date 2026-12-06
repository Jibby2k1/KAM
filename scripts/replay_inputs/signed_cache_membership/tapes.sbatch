#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c SOURCE.sha256
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
g++ -std=c++17 -O2 -Wall -Wextra -Werror source/exact_audit.cpp -o exact_audit
/blue/uf-dsi/rvalle1/venvs/kam/bin/python -B new_tapes.py source tape "${2:?}" "${3:?}" "${4:?}" "${5:?}" "${6:?}" ./exact_audit

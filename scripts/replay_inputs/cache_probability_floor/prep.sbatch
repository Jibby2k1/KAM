#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c INPUTS.sha256
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python=/blue/uf-dsi/rvalle1/venvs/kam/bin/python
if [[ "${2:?}" == fresh && ! -s new_tape/receipt.json ]]; then
  g++ -std=c++17 -O2 -Wall -Wextra -Werror source/exact_audit.cpp -o exact_audit
  "$python" -B new_sources.py source "$3/tape" "$5" "$4" new_tape ./exact_audit
fi
exec "$python" -B features.py "${3:?}" "${4:?}/tape" new_tape features "$2"

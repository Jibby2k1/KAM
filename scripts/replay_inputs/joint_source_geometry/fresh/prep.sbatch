#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c INPUTS.sha256
export PYTHONPATH="${2:?}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
g++ -std=c++17 -O2 -Wall -Wextra -Werror exact_audit.cpp -o exact_audit
exec /blue/uf-dsi/rvalle1/venvs/kam/bin/python -B confirmation_tape.py . "$2/tape" "$3" "$4" "$5" "$6" tape ./exact_audit

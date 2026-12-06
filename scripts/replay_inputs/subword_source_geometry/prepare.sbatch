#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c SOURCE_INPUTS.sha256
sha256sum --quiet -c TAPE_INPUTS.sha256
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2
g++ -std=c++17 -O2 -Wall -Wextra -Werror exact_audit.cpp -o exact_audit
exec /blue/uf-dsi/rvalle1/venvs/kam/bin/python -B prepare.py . ./exact_audit tape

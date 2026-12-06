#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
native="${2:?}"
strong="${3:?}"
signed="${4:?}"
verifier="${5:?}"
sha256sum --quiet -c SOURCE_REGISTRATION.sha256
sha256sum --quiet -c SOURCE_PREP.sha256
sha256sum --quiet -c TRANSFER_INPUTS.sha256
export PYTHONPATH="$verifier" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python=/blue/uf-dsi/rvalle1/venvs/kam/bin/python
g++ -std=c++17 -O2 -Wall -Wextra -Werror exact_audit.cpp -o exact_audit
if [[ ! -f tape/receipt.json ]]; then
  "$python" -B holdout_tape.py . "$native/tape" "$strong" "$signed" "$verifier" tape ./exact_audit
fi
exec "$python" -B transfer_features.py "$native" tape features

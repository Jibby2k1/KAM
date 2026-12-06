#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c TRANSFER_INPUTS.sha256
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2
python=/blue/uf-dsi/rvalle1/venvs/kam/bin/python
"$python" -B transfer_tape.py "${2:?}" . transfer_tape ./exact_audit
exec "$python" -B bank.py transfer_tape transfer_bank

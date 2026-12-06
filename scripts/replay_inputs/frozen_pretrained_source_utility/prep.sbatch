#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c PREP.sha256
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2
python=/blue/uf-dsi/rvalle1/venvs/kam/bin/python
test -f corpus.parquet
test -f tokenizer.json
g++ -std=c++17 -O2 -Wall -Wextra -Werror exact_audit.cpp -o exact_audit
"$python" -B prepare.py . ./exact_audit tape
"$python" -B bank.py tape bank
if [[ -n "${2:-}" ]]; then
  "$python" -B transfer_tape.py "$2" . transfer_tape ./exact_audit
  "$python" -B bank.py transfer_tape transfer_bank
fi

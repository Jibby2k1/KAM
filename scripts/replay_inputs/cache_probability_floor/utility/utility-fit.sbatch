#!/usr/bin/env bash
set -euo pipefail
umask 077
out="${1:?}"
record="${2:?}"
prior="${3:?}"
cd "$out"
sha256sum --quiet -c UTILITY_FIT.sha256
export PYTHONPATH="$record" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python=/blue/uf-dsi/rvalle1/venvs/kam/bin/python
if ! "$python" -Bc 'import json; import sys; sys.exit(not json.load(open("oracle.json"))["advance"])'; then
  echo "The registered two-source oracle gate did not advance."
  exit 0
fi
seeds=(942661 942673 942707)
exec "$python" -B utility_fit.py "$record" "$prior" "$out" "${seeds[SLURM_ARRAY_TASK_ID]}"

#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
export PYTHONPATH="${4:?}:${2:?}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum --quiet -c TRANSFER_SCORE.sha256
/blue/uf-dsi/rvalle1/venvs/kam/bin/python -B - "$@" <<'PY'
from pathlib import Path
import sys
from transfer_score import commitments, score

out, record, prior, utility = map(Path, sys.argv[1:])
freeze, arms = commitments(record, prior, utility, out)
score(out, freeze, arms, out / "transfer-replay.json")
PY
cmp transfer-result.json transfer-replay.json
sha256sum transfer-result.json > HPG-REPLAY.txt

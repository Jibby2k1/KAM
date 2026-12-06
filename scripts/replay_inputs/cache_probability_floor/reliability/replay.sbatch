#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c FIT.sha256
sha256sum --quiet -c SCORE.sha256
export PYTHONPATH="$2" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python=/blue/uf-dsi/rvalle1/venvs/kam/bin/python
"$python" -B - "$@" <<'PY'
from pathlib import Path
import sys
from score_router import seal, audit
from signed import read

home,record,prior,utility=map(Path,sys.argv[1:])
stamp,fit=seal(record,prior,utility,home)
receipt=home/"run"/"SEALED.json"
assert stamp==read(receipt)
from unittest.mock import patch
from native_tape import write
with patch("score_router.write", lambda _, data: write(home/"run"/"replay.json",data)):
    audit(record,utility,home,fit,receipt)
PY
cmp run/replay.json run/result.json
sha256sum run/result.json > HPG-REPLAY.txt

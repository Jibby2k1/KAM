#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c TRANSFER.sha256
export PYTHONPATH="${2:?}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
g++ -std=c++17 -O2 -Wall -Wextra -Werror exact_audit.cpp -o exact_audit
/blue/uf-dsi/rvalle1/venvs/kam/bin/python -B - <<'PY'
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
with TemporaryDirectory() as p:
    t=Path(p)
    a=bytes(range(128))
    (t/"train").write_bytes(bytes(87)+a+bytes(1865))
    (t/"queries").write_bytes(a+a[::-1])
    out=subprocess.check_output(["./exact_audit",t/"queries",t/"train",t/"found"],text=True)
    assert out.strip()=="1953 2 1" and (t/"found").read_bytes()==a
    print("Scanner verified on an unaligned exact hit and an unrelated key")
PY
/blue/uf-dsi/rvalle1/venvs/kam/bin/python -B build_transfer.py . "$PYTHONPATH/tape" tape ./exact_audit

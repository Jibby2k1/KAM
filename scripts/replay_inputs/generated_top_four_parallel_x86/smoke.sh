#!/usr/bin/env bash
set -euo pipefail
stage=${1:?stage}
locksha=${2:?sealed manifest SHA-256}
output="$stage/x86-smoke"
python=/blue/uf-dsi/rvalle1/venvs/kam/bin/python
bash "$stage/prepare.sh" "$stage" "$output" "$locksha"
cpus=$(cd "$stage" && "$python" -B - <<'PY'
from collections import defaultdict
import os
from runner import topology
cells=defaultdict(dict)
for cpu in sorted(os.sched_getaffinity(0)):
    t=topology(cpu)
    if len(t['numa'])==1:
        cells[t['socket'],tuple(t['numa'])].setdefault(t['core'],cpu)
for cpus in cells.values():
    if len(cpus)>=2:
        print(','.join(map(str,list(cpus.values())[:2])))
        break
else:
    raise SystemExit('no legal smoke placement')
PY
)
unset PYTHONOPTIMIZE
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE OMP_PROC_BIND=FALSE
exec timeout 60s nice -n 10 taskset -c "$cpus" "$python" -B "$stage/runner.py" smoke --output "$output"

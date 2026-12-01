#!/usr/bin/env bash
set -euo pipefail
stage=${1:?stage path}
output=${2:?fresh output directory}
locksha=${3:?sealed manifest SHA-256}
python=/blue/uf-dsi/rvalle1/venvs/kam/bin/python
bash "$stage/prepare_runtime.sh" "$stage" "$output" "$locksha"
cpus=$("$python" -B - "$stage" <<'PY'
import os
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
from oracle_x86 import cpu_topology
rows = [cpu_topology(cpu) for cpu in sorted(os.sched_getaffinity(0))]
for first in rows:
    for second in rows:
        if second['socket'] == first['socket'] and second['numa'] == first['numa'] and second['core'] != first['core']:
            print(f"{first['cpu']},{second['cpu']}")
            sys.exit(0)
raise SystemExit('No pair of physical CPUs in the same NUMA domain')
PY
)
unset PYTHONOPTIMIZE
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$stage/source:$stage/source/scripts"
exec nice -n 10 taskset -c "$cpus" "$python" -B "$stage/oracle_x86.py" smoke --output "$output"

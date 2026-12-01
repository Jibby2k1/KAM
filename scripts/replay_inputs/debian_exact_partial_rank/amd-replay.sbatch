#!/usr/bin/env bash
#SBATCH --job-name=kam-partial-rank-x86
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-dev
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --nice=1500
#SBATCH --output=rank-x86-%j.out
#SBATCH --error=rank-x86-%j.err

set -euo pipefail
module load pytorch/2.8.0
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
[[ "$(uname -m)" == x86_64 ]]
python -B - <<'PY'
import json, os, platform
from pathlib import Path
source = Path('/proc/cpuinfo').read_text()
model = next(line.partition(':')[2].strip() for line in source.splitlines() if line.startswith('model name'))
print(json.dumps({'hardware': model, 'platform': platform.machine(), 'affinity_count': len(os.sched_getaffinity(0)), 'purpose': 'generated ranking benchmark', 'gpu_devices':0}), flush=True)
assert len(os.sched_getaffinity(0)) == 1
PY
exec python -B run.py "x86-receipt-${SLURM_JOB_ID:?}.json"

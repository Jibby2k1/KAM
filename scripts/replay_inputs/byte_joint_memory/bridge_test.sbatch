#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
module load pytorch/2.8.0
export PYTHONPATH="${2:?}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
sha256sum --quiet -c TRAIN_LOCK.sha256
sha256sum --quiet -c TEST_LOCK.sha256
python - <<'PY'
import hashlib,json
from pathlib import Path
pin=json.loads(Path("JOINT_FIT_SEAL.json").read_text())
for seed,expected in pin["fits"].items():
 assert hashlib.sha256(Path(f"fit/fit-{seed}.json").read_bytes()).hexdigest()==expected
assert hashlib.sha256(Path("count-fit.json").read_bytes()).hexdigest()==pin["count_fit"]
PY
seeds=(611479 611489 611521)
python -B bridge_train.py test "${3:?}" fit "${seeds[SLURM_ARRAY_TASK_ID]}"

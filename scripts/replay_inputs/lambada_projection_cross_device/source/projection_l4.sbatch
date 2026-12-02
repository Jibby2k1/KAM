#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --job-name=kam-e196-layer0-kproj-l4
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:12:00
set -euo pipefail
umask 077
stage=$1
model=$2
protocol=$3
fixture=$4
cd "$stage"
sha256sum -c E192_STAGE.sha256 --quiet
sha256sum -c INHERITED_E186.sha256 --quiet
sha256sum -c RUNTIME_REPAIR.sha256 --quiet
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$stage:$model:$model/runtime:$model/repo/scripts:$model/repo"
work="$stage/run-${SLURM_JOB_ID:?}"
python -B l4_runtime.py --model-root "$model" --work "$work" --protocol "$protocol" --fixture "$fixture"
python -B - "$work" <<'PY'
from pathlib import Path
import json
import sys

work = Path(sys.argv[1])
terminal = json.loads((work / "terminal.json").read_bytes())
files = sorted(work.glob("isolated-*.json"))
assert terminal["runtime"]["gpu"] == "NVIDIA L4"
assert terminal["status"] == "generated-only-complete" and len(files) == 3
peak = max(max(json.loads(file.read_bytes())["device_peak"].values()) for file in files)
assert peak <= 21 * 2**30, peak
(work / "l4-scheduler-guard.json").write_text(json.dumps(
    {"gpu": "NVIDIA L4", "limit_bytes": 21 * 2**30, "peak_bytes": peak, "passed": True}
) + "\n")
PY

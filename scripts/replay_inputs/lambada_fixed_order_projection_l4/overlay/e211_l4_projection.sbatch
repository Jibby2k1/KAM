#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --job-name=kam-e211-fixed-projection-l4
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:15:00
set -euo pipefail
umask 077
stage=$1
model=$2
lock=$3
cd "$stage"
test "$(sha256sum E211_STAGE.sha256 | cut -d' ' -f1)" = "$lock"
sha256sum -c E211_STAGE.sha256 --quiet
sha256sum -c E207_STAGE.sha256 --quiet
sha256sum -c E192_STAGE.sha256 --quiet
sha256sum -c INHERITED_E186.sha256 --quiet
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$stage:$model:$model/runtime:$model/repo/scripts:$model/repo"
export TRITON_CACHE_DIR="$stage/triton-cache-${SLURM_JOB_ID:?}"
work="$stage/run-$SLURM_JOB_ID"
python -B l4_fixed_runtime.py --model-root "$model" --work "$work" --protocol 8e2d299408439db868cb6a600042938823d5fd28c380c8a774b2eedd8ab062cf --cpu-fixture b65819eb83e9f9816afe6a9aa536f6cd4cf4dcf1861af7f222a4d5d7f9dcac8b
python -B - "$work" <<'PY'
from hashlib import file_digest
import json
from pathlib import Path
import sys

run = Path(sys.argv[1])
terminal = json.loads((run / "terminal.json").read_bytes())
assert terminal["runtime"]["gpu"] == "NVIDIA L4" and terminal["status"] == "generated-only-complete"
peaks = []
for tag, pin in terminal["work_sha256s"].items():
    file = run / f"projection-{tag}.json"
    with file.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == pin
    peaks.append(max(json.loads(file.read_bytes())["peak"].values()))
peak, ceiling = max(peaks), 21 * 2**30
assert peak <= ceiling
(run / "l4-device-guard.json").write_text(json.dumps({"peak_bytes": peak, "ceiling_bytes": ceiling, "passed": True}) + "\n")
PY

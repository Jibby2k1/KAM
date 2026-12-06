#!/usr/bin/env bash
set -euo pipefail
umask 077
prior=${1:?}
previous=${2:?}
learned=${3:?}
cd "${4:?}"
sha256sum --quiet -c SCORE.sha256
export PYTHONPATH="$PWD:$prior:$previous:$learned"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 CUBLAS_WORKSPACE_CONFIG=:4096:8
/blue/uf-dsi/rvalle1/venvs/kam/bin/python -B - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from score_complement import run,signature
from readout import read

torch.use_deterministic_algorithms(True)
root=Path.cwd()
with TemporaryDirectory(prefix="fusion_replay_",dir=root) as tmp:
    stage=Path(tmp)
    for name in ("SEALED.json","fits","features","PROTOCOL.md","capture_complement.py"):
        (stage/name).symlink_to(root/name)
    assert signature(stage)==read(stage/"SEALED.json")
    run(stage)
    assert (stage/"result.json").read_bytes()==(root/"result.json").read_bytes()
print("Sealed fresh fusion result reproduced byte for byte.")
PY

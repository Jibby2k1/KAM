#!/usr/bin/env bash
set -euo pipefail
umask 077
original=${1:?}
cd "${2:?}"
sha256sum --quiet -c SCORE.sha256
sha256sum --quiet -c TEMPORAL.sha256
export PYTHONPATH="$original"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 CUBLAS_WORKSPACE_CONFIG=:4096:8
/blue/uf-dsi/rvalle1/venvs/kam/bin/python -B - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import torch

from readout import read
from state_score import run, signatures
from temporal_score import run as temporal_run

torch.use_deterministic_algorithms(True)
root=Path.cwd()
with TemporaryDirectory(prefix="state_replay_",dir=root) as tmp:
    replay=Path(tmp)
    for name in ("features","fits","PROTOCOL.md","SEALED.json"):
        (replay/name).symlink_to(root/name)
    assert signatures(replay)==read(replay/"SEALED.json")
    run(replay,replay/"SEALED.json")
    assert (replay/"result.json").read_bytes()==(root/"result.json").read_bytes()
    temporal=replay/"temporal"
    temporal.mkdir()
    for name in ("features","fresh_tape"):
        (temporal/name).symlink_to(root/"temporal"/name)
    temporal_run(replay,temporal)
    assert (temporal/"result.json").read_bytes()==(root/"temporal"/"result.json").read_bytes()
print("Both sealed aggregates reproduced byte for byte.")
PY

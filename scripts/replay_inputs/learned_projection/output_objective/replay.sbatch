#!/usr/bin/env bash
set -euo pipefail
umask 077
prior=${1:?}
previous=${2:?}
cd "${3:?}"
sha256sum --quiet -c OBJECTIVE_EVAL.sha256
export PYTHONPATH="$PWD:$prior:$previous"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1
export KAM_PROJECTION_PRIOR="$prior" KAM_PROJECTION_PREVIOUS="$previous"
/blue/uf-dsi/rvalle1/venvs/kam/bin/python -B - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import torch

from output_objective.score_opened import run

torch.use_deterministic_algorithms(True)
root=Path.cwd()
prior=Path(os.environ["KAM_PROJECTION_PRIOR"])
previous=Path(os.environ["KAM_PROJECTION_PREVIOUS"])
with TemporaryDirectory(prefix="output_replay_",dir=root) as tmp:
    stage=Path(tmp)
    for name in ("fits","features","basis.npz","basis.json","learn_capture.py","PROTOCOL.md","SEALED.json"):
        (stage/name).symlink_to(root/name)
    nested=stage/"output_objective"
    nested.mkdir()
    for name in ("fits","train-moments.json","PROTOCOL.md"):
        (nested/name).symlink_to(root/"output_objective"/name)
    run(prior,previous,stage)
    assert (nested/"opened-result.json").read_bytes()==(root/"output_objective"/"opened-result.json").read_bytes()
print("Opened output-objective aggregate reproduced byte for byte.")
PY

#!/usr/bin/env bash
set -euo pipefail
umask 077
prior=${1:?}
previous=${2:?}
cd "${3:?}"
sha256sum --quiet -c FIT.sha256
sha256sum --quiet -c SCORE.sha256
export PYTHONPATH="$PWD:$prior:$previous"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1
export KAM_REPLAY_PRIOR="$prior" KAM_REPLAY_PREVIOUS="$previous" KAM_REPLAY_ROLE="${4:?}"
/blue/uf-dsi/rvalle1/venvs/kam/bin/python -B - <<'PY'
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from learn_score import run, signature
from readout import read

torch.use_deterministic_algorithms(True)
root=Path.cwd()
role=os.environ["KAM_REPLAY_ROLE"]
prior=Path(os.environ["KAM_REPLAY_PRIOR"])
previous=Path(os.environ["KAM_REPLAY_PREVIOUS"])
assert signature(root,previous)==read(root/"SEALED.json")
with TemporaryDirectory(prefix="replay_",dir=root) as work:
    out=Path(work)/f"{role}-result.json"
    run(prior,root,role,out)
    assert out.read_bytes()==(root/f"{role}-result.json").read_bytes()
print(f"{role} held aggregate reproduced byte for byte.")
PY

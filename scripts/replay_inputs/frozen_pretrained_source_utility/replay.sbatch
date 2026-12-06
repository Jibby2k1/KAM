#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?}"
sha256sum --quiet -c SCORE.sha256
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
/blue/uf-dsi/rvalle1/venvs/kam/bin/python -B - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

from score import seal, run
from readout import read

root = Path.cwd()
original = root / "run" / "result.json"
with TemporaryDirectory(prefix="held-replay-", dir=root) as tmp:
    replay = Path(tmp)
    for name in ("features", "tape", "bank", "transfer_tape", "transfer_bank",
                 "PROTOCOL.md", "CHECKPOINT_LOCK.json", "capture.py"):
        (replay / name).symlink_to(root / name)
    (replay / "run").mkdir()
    for name in ("MASS.json", "SEALED.json", "fit-220517.json", "fit-220531.json", "fit-220549.json"):
        shutil.copy2(root / "run" / name, replay / "run" / name)
    lock, params = seal(replay)
    commit = replay / "run" / "SEALED.json"
    assert lock == read(commit)
    run(replay, params, commit)
    assert original.read_bytes() == (replay / "run" / "result.json").read_bytes()
print("Sealed held result reproduced byte for byte.")
PY

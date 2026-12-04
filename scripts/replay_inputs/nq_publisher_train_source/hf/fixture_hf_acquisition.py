"""Exercise shell acquisition using only invented bytes and a local curl substitute."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


SHIM = r'''
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import time

fixture = Path(os.environ['KAM_FIXTURE_ROOT'])
state = fixture / 'state.json'
with state.open('r+') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    statuses = json.load(lock)
    statuses['active'] += 1
    statuses['peak'] = max(statuses['active'], statuses['peak'])
    statuses['calls'] += 1
    lock.seek(0)
    json.dump(statuses, lock)
    lock.truncate()
url = sys.argv[-1]
assert url.startswith('https://huggingface.co/datasets/google-research-datasets/natural_questions/resolve/e8103d566bef4154c2c12b17c6095ec5275840cc/default/')
name = url.split('/')[-1].split('?', 1)[0]
try:
    time.sleep(.06)
    shutil.copyfile(fixture / 'publisher' / name, sys.argv[sys.argv.index('--output') + 1])
finally:
    with state.open('r+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        statuses = json.load(lock)
        statuses['active'] -= 1
        lock.seek(0)
        json.dump(statuses, lock)
        lock.truncate()
'''


def exercise(root):
    publisher, staged, binary = (root / name for name in ("publisher", "stage", "bin"))
    for directory in (publisher, staged, binary):
        directory.mkdir(mode=0o700)
    members = []
    for number in range(6):
        item = f"train-{number:05d}-of-00287.parquet"
        raw = (f"fictional transport fixture {number}\n" * (number + 1)).encode()
        (publisher / item).write_bytes(raw)
        members.append(f"{item}\t{len(raw)}\t{hashlib.sha256(raw).hexdigest()}\tdefault/{item}\n")
    table = root / "manifest.tsv"
    table.write_text("".join(members))
    python = binary / "python-fixture"
    python.write_text('''#!/bin/bash
if [[ ${2-} == */nq_parquet_source.py ]]; then
  cat -- "$KAM_FIXTURE_MANIFEST"
else
  exec "$KAM_TEST_PYTHON" "$@"
fi
''')
    curl = binary / "curl"
    curl.write_text(f"#!{sys.executable}\n" + SHIM)
    python.chmod(0o700)
    curl.chmod(0o700)
    state = root / "state.json"
    state.write_text(json.dumps({"active": 0, "peak": 0, "calls": 0}))
    path = root / "unused-authority.json"
    launcher, prefix = Path(__file__).with_name("acquire_hf_train.sh"), "6"
    env = {**os.environ, "PATH": str(binary) + ":" + os.environ["PATH"], "PYTHON_BIN": str(python),
           "KAM_FIXTURE_MANIFEST": str(table), "KAM_FIXTURE_ROOT": str(root), "KAM_TEST_PYTHON": sys.executable}
    args = ["bash", str(launcher), str(path), str(staged), prefix]
    subprocess.run(args, capture_output=True, check=True, env=env)
    assert json.loads(state.read_text()) == {"active": 0, "peak": 2, "calls": 6}
    assert all((staged / f.name).read_bytes() == f.read_bytes() for f in publisher.iterdir())
    subprocess.run(args, capture_output=True, check=True, env=env)
    assert json.loads(state.read_text())["calls"] == 6
    damaged = sorted(staged.iterdir())[0]
    damaged.write_text("damaged fake bytes")
    failure = subprocess.run(args, capture_output=True, env=env)
    assert failure.returncode != 0 and b"Publisher member failed" in failure.stderr
    assert damaged.read_text() == "damaged fake bytes" and json.loads(state.read_text())["calls"] == 6


def main():
    os.umask(0o077)
    with TemporaryDirectory() as directory:
        exercise(Path(directory))
    print("invented HTTPS transport max-two concurrency, exact reuse and corrupt-file refusal passed")


if __name__ == "__main__":
    main()

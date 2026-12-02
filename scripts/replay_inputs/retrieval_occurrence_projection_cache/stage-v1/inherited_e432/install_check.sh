#!/bin/sh
set -eu
python=${1:-python3}
here=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
cd "$here"
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum -c E432_STAGE.sha256
else
  shasum -a 256 -c E432_STAGE.sha256
fi
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$python" -B fixture_e432.py

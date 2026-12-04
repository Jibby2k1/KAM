#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
cd "$stage"
sha256sum -c --quiet SOURCE.sha256 GRADER.sha256 FORMAT.sha256
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
module load pytorch/2.8.0
source "/blue/uf-dsi/$USER/venvs/kam/bin/activate"
exec python -B diagnose_reader_format.py --stage "$stage" --release "$stage/owner-grade" \
  --output "$stage/noaa-reader-format.safe.json"

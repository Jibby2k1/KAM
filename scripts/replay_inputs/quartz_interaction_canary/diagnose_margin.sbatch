#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
owner_key=$2
wire_sha=$3
raw_sha=$4
key_sha=$5
grade_sha=$6
cd "$stage"
[[ $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256 GRADER.sha256 DIAGNOSTIC.sha256
test ! -e margin-diagnostic.safe.json

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
module load pytorch/2.8.0
source "/blue/uf-dsi/$USER/venvs/kam/bin/activate"
exec python -B diagnose_margin.py --raw canary-raw-scores.private.json --raw-sha256 "$raw_sha" \
  --wire wire.private.json --wire-sha256 "$wire_sha" --owner-key "$owner_key" --owner-key-sha256 "$key_sha" \
  --original-grade canary.safe.json --original-grade-sha256 "$grade_sha" \
  --protocol PROSPECT.md --diagnostic-protocol MARGIN_DIAGNOSTIC_PROSPECT.md --out margin-diagnostic.safe.json

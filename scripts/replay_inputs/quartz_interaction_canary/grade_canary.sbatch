#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
owner_key=$2
wire_sha=$3
raw_sha=$4
key_sha=$5
cd "$stage"
[[ $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256 GRADER.sha256
test -r "$owner_key" && test ! -e canary.safe.json

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
module load pytorch/2.8.0
source "/blue/uf-dsi/$USER/venvs/kam/bin/activate"
exec python -B grade_canary.py --raw canary-raw-scores.private.json --raw-sha256 "$raw_sha" \
  --wire wire.private.json --wire-sha256 "$wire_sha" --owner-key "$owner_key" --owner-key-sha256 "$key_sha" \
  --protocol PROSPECT.md --model-receipt "/blue/bala1s/$USER/kam_llama3_factorial_v1/model-sha256.txt" \
  --model-receipt-sha256 d05cf9e23791cef700188ca67c41c889cb94c69c038b00af1c8fe21de5b505ab \
  --out canary.safe.json

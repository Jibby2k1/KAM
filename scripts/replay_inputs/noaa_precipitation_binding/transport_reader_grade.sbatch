#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
owner_release=$2
wire_sha=$3
raw_sha=$4
release_sha=$5
grade_sha=$6
cd "$stage"
[[ $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256 GRADER.sha256
test -r "$owner_release/custody/grade_key.json"
test ! -e noaa-reader-transport.safe.json

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
module load pytorch/2.8.0
source "/blue/uf-dsi/$USER/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
exec python -B reduce_transport_reader.py \
  --raw-scores "$stage/noaa-reader-transport-raw-scores.private.json" --raw-sha256 "$raw_sha" \
  --wire "$stage/transport-token-tape.private.json" --wire-sha256 "$wire_sha" \
  --release-dir "$owner_release" --release-sha256 "$release_sha" --grade-key-sha256 "$grade_sha" \
  --output "$stage/noaa-reader-transport.safe.json"

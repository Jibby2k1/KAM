#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
geometry_stage=$2
cd "$stage"
[[ $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256

runtime=/blue/uf-dsi/$USER
residual=$runtime/kam_wikisql_residual_patch_v1
(cd "$residual" && sha256sum -c --quiet SOURCE.sha256)
module load pytorch/2.8.0
source "$runtime/venvs/kam/bin/activate"
exec python -B code/wikisql_fixed_route_donor/donor_source.py \
  --geometry-stage "$geometry_stage" \
  --geometry-manifest-sha256 4eaef35d5a7f9e58d333c2d6bed7111e8a1409009abacdda47ba38ff7ebe8c8e \
  --layout-stage "$residual" --protocol code/wikisql_fixed_route_donor/PROTOCOL.md \
  --protocol-sha256 a713c98fbcebe0c0fd32fe270c892f26d462c9109a0f41f8904af14f9079edfd \
  --out "$stage/overlay"

#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
geometry_sha=$2
mass_sha=$3
cd "$stage"
[[ $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256 STOCK.sha256 CHOOSER.sha256 EDIT.sha256 REDUCER.sha256
test ! -e source-specificity.safe.json

manifest=edited-score-tapes.sha256
pending=$(mktemp "$stage/.edit-seal.XXXXXX")
trap 'rm -f -- "$pending"' EXIT
sha256sum source-specificity-731201.private.json source-specificity-731211.private.json \
  source-specificity-731221.private.json > "$pending"
if test -e "$manifest"; then
    cmp "$manifest" "$pending"
    rm -f -- "$pending"
else
    mv -- "$pending" "$manifest"
fi
manifest_sha=$(sha256sum "$manifest" | cut -d ' ' -f1)

runtime=/blue/uf-dsi/$USER
band=$runtime/kam_wikisql_layer_band_dev_v1
residual=$runtime/kam_wikisql_residual_patch_v1
(cd "$band" && sha256sum -c --quiet SOURCE.sha256 GRADER.sha256)
(cd "$residual" && sha256sum -c --quiet SOURCE.sha256)
export PYTHONPATH="$stage/code/wikisql_band_source_specificity:$band"
module load pytorch/2.8.0
source "$runtime/venvs/kam/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

exec python -B code/wikisql_band_source_specificity/reduce_specificity.py \
  --stage "$stage" --edit-manifest "$stage/$manifest" --edit-manifest-sha256 "$manifest_sha" \
  --geometry-stage "$stage/geometry" --geometry-manifest-sha256 "$geometry_sha" \
  --mass-stage "$stage/mass-selection" --mass-manifest-sha256 "$mass_sha" --layout-stage "$residual" \
  --development-receipt layer-band-development.safe.json --protocol code/wikisql_band_source_specificity/PROTOCOL.md \
  --edge-development-receipt "$band/edge-bundle.safe.json" --out "$stage/source-specificity.safe.json"

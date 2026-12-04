#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
geometry_sha=$2
cd "$stage"
[[ $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256 STOCK.sha256 CHOOSER.sha256
test ! -e mass-selection

manifest=stock-profile-tapes.sha256
pending=$(mktemp "$stage/.stock-seal.XXXXXX")
trap 'rm -f -- "$pending"' EXIT
sha256sum stock-mass-731201.private.json stock-mass-731211.private.json stock-mass-731221.private.json > "$pending"
if test -e "$manifest"; then
    cmp "$manifest" "$pending"
    rm -f -- "$pending"
else
    mv -- "$pending" "$manifest"
fi
manifest_sha=$(sha256sum "$manifest" | cut -d ' ' -f1)

runtime=/blue/uf-dsi/$USER
band=$runtime/kam_wikisql_layer_band_dev_v1
(cd "$band" && sha256sum -c --quiet SOURCE.sha256 GRADER.sha256)
export PYTHONPATH="$stage/code/wikisql_band_source_specificity:$band"
module load pytorch/2.8.0
source "$runtime/venvs/kam/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

exec python -B code/wikisql_band_source_specificity/select_mass_match.py \
  --geometry-stage "$stage/geometry" --geometry-manifest-sha256 "$geometry_sha" \
  --stage "$stage" --stock-manifest "$stage/$manifest" --stock-manifest-sha256 "$manifest_sha" \
  --protocol code/wikisql_band_source_specificity/PROTOCOL.md --development-receipt layer-band-development.safe.json \
  --edge-development-receipt "$band/edge-bundle.safe.json" --out "$stage/mass-selection"

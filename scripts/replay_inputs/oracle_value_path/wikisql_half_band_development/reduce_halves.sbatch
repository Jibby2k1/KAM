#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
cd "$stage"
[[ $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256 GRADER.sha256
test ! -e half-band-development.safe.json

manifest=half-band-tapes.sha256
pending=$(mktemp "$stage/.half-seal.XXXXXX")
trap 'rm -f -- "$pending"' EXIT
sha256sum half-band-731201.private.json half-band-731211.private.json half-band-731221.private.json > "$pending"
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
preoption=$runtime/kam_wikisql_preoption_v2
for reference in "$band" "$residual" "$preoption"; do
    (cd "$reference" && sha256sum -c --quiet SOURCE.sha256)
done
(cd "$band" && sha256sum -c --quiet GRADER.sha256)
(cd "$preoption" && sha256sum -c --quiet NATIVE.sha256)
export PYTHONPATH="$stage:$band"
module load pytorch/2.8.0
source "$runtime/venvs/kam/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

exec python -B reduce_halves.py --stage "$stage" --archived-band-stage "$band" \
  --layout-stage "$residual" --boundary-receipt "$preoption/preoption-boundary.safe.json" \
  --development-receipt "$band/layer-band-development.safe.json" --held-band-receipt held-band-confirmation.safe.json \
  --protocol PROTOCOL.md --edge-development-receipt "$band/edge-bundle.safe.json" \
  --tape-manifest "$stage/$manifest" --tape-manifest-sha256 "$manifest_sha" --out "$stage/half-band-development.safe.json"

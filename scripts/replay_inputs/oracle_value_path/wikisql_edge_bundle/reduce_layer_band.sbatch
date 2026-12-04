#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
cd "$stage"
[[ $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256 GRADER.sha256
receipt=layer-band-worker-scores.sha256
test ! -e layer-band-development.safe.json
pending=$(mktemp "$stage/.layer-band-seal.XXXXXX")
trap 'rm -f -- "$pending"' EXIT
sha256sum layer-band-731201.private.json layer-band-731211.private.json layer-band-731221.private.json > "$pending"
if test -e "$receipt"; then
    cmp "$receipt" "$pending"
    rm -f -- "$pending"
else
    mv -- "$pending" "$receipt"
fi
tape_pin=$(sha256sum "$receipt" | cut -d ' ' -f1)

module load pytorch/2.8.0
source "/blue/uf-dsi/$USER/venvs/kam/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
prior=/blue/uf-dsi/$USER/kam_oracle_address_value_v2
wiki=/blue/uf-dsi/$USER/kam_wikisql_strict_compact_v1
residual=/blue/uf-dsi/$USER/kam_wikisql_residual_patch_v1
preoption=/blue/uf-dsi/$USER/kam_wikisql_preoption_v2
edge=/blue/uf-dsi/$USER/kam_wikisql_edge_bundle_v1
for reference in "$prior" "$wiki" "$residual" "$preoption" "$edge"; do
    (cd "$reference" && sha256sum -c --quiet SOURCE.sha256)
done
(cd "$edge" && sha256sum -c --quiet REDUCER.sha256)
export PYTHONPATH="$stage:$edge:$preoption:$residual:$wiki:$prior:$prior/runtime/scripts:$prior/runtime"

exec python -B reduce_layer_band.py --stage "$stage" --layout-stage "$residual" --legacy-stage "$edge" \
    --boundary-receipt "$preoption/preoption-boundary.safe.json" --tape-manifest "$stage/$receipt" \
    --tape-manifest-sha256 "$tape_pin" --protocol "$stage/LAYER_BAND_LOCALIZATION.md" \
    --development-receipt "$stage/edge-bundle.safe.json" --public-held-gate "$stage/held-flash-edge.safe.json" \
    --output "$stage/layer-band-development.safe.json"

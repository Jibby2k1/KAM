#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
worker_array=$2
overlay_sha=$3
[[ "$worker_array" =~ ^[0-9]+$ ]]
cd "$stage"
[[ $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256 GPU.sha256 OWNER.sha256

runtime=/blue/uf-dsi/$USER
band=$runtime/kam_wikisql_layer_band_dev_v1
geometry=$runtime/kam_wikisql_band_source_specificity_v2
residual=$runtime/kam_wikisql_residual_patch_v1
(cd "$band" && sha256sum -c --quiet SOURCE.sha256 GRADER.sha256)
(cd "$geometry" && sha256sum -c --quiet SOURCE.sha256)
(cd "$residual" && sha256sum -c --quiet SOURCE.sha256)

jobs=()
accounting=$(sacct --allocations --noheader --parsable2 -j "$worker_array" -o JobIDRaw,JobID,Account,State,ExitCode)
while IFS='|' read -r raw logical account state code; do
    if [[ "$logical" =~ ^${worker_array}_([0-2])$ ]]; then
        index=${BASH_REMATCH[1]}
        [[ "$raw" =~ ^[0-9]+$ && "$account" == uf-sps && "$state" == COMPLETED && "$code" == 0:0 ]]
        [[ -z ${jobs[index]+defined} ]]
        jobs[index]=$raw
    fi
done <<< "$accounting"
[[ ${#jobs[@]} == 3 ]]

manifest=donor-worker-tapes.sha256
draft=$(mktemp "$stage/.donor-tapes.XXXXXX")
trap 'rm -f -- "$draft"' EXIT
sha256sum fixed-route-donor-731201.private.json fixed-route-donor-731211.private.json fixed-route-donor-731221.private.json > "$draft"
if test -e "$manifest"; then
    cmp "$manifest" "$draft"
else
    mv -- "$draft" "$manifest"
fi
tape_sha=$(sha256sum "$manifest" | cut -d ' ' -f1)

export PYTHONPATH="$stage/code/wikisql_fixed_route_donor:$band"
module load pytorch/2.8.0
source "$runtime/venvs/kam/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python -B code/wikisql_fixed_route_donor/reduce_donor_exchange.py \
  --stage "$stage" --tape-manifest "$stage/$manifest" --tape-manifest-sha256 "$tape_sha" \
  --geometry-stage "$geometry/geometry" \
  --geometry-manifest-sha256 4eaef35d5a7f9e58d333c2d6bed7111e8a1409009abacdda47ba38ff7ebe8c8e \
  --overlay-stage "$stage/overlay" --overlay-manifest-sha256 "$overlay_sha" \
  --layout-stage "$residual" --archived-band-stage "$band" \
  --protocol code/wikisql_fixed_route_donor/PROTOCOL.md \
  --development-receipt "$geometry/layer-band-development.safe.json" \
  --edge-development-receipt "$band/edge-bundle.safe.json" --held-band-receipt held-band-confirmation.safe.json \
  --job-ids "${jobs[@]}" --out "$stage/fixed-route-donor.safe.json"

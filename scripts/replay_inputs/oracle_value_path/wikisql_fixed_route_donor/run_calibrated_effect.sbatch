#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
mode=$2
overlay_sha=$3
cd "$stage"
[[ $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256 CALIBRATED.sha256 EFFECT.sha256

runtime=/blue/uf-dsi/$USER
prior=$runtime/kam_oracle_address_value_v2
wiki=$runtime/kam_wikisql_strict_compact_v1
residual=$runtime/kam_wikisql_residual_patch_v1
preoption=$runtime/kam_wikisql_preoption_v2
edge=$runtime/kam_wikisql_edge_bundle_v1
band=$runtime/kam_wikisql_layer_band_dev_v1
held=$runtime/kam_wikisql_held_edge_v1
geometry=$runtime/kam_wikisql_band_source_specificity_v2
original=$runtime/kam_wikisql_fixed_route_donor_v1
for reference in "$prior" "$wiki" "$residual" "$preoption" "$edge" "$band" "$held" "$geometry" "$original"; do
    (cd "$reference" && sha256sum -c --quiet SOURCE.sha256)
done
(cd "$preoption" && sha256sum -c --quiet NATIVE.sha256)
(cd "$geometry" && sha256sum -c --quiet STOCK.sha256)
source_leaf=$held/replay/scripts/replay_inputs/wikisql_held_edge_source
export PYTHONPATH="$stage/code/wikisql_fixed_route_donor:$geometry/code/wikisql_band_source_specificity:$band:$source_leaf:$edge:$preoption:$residual:$wiki:$prior:$prior/runtime/scripts:$prior/runtime"

module load pytorch/2.8.0
source "$runtime/venvs/kam/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

base=/blue/bala1s/$USER
seeds=(731201 731211 731221)
flags=()
case "$mode" in
    canary) index=0; flags+=(--canary) ;;
    full) index=${SLURM_ARRAY_TASK_ID:?}; [[ $index =~ ^[0-2]$ ]]; test -r calibrated-donor-effect-canary-731201.safe.json ;;
    *) exit 2 ;;
esac
seed=${seeds[index]}
exec python -B code/wikisql_fixed_route_donor/run_calibrated_donor_effect.py \
  --root "$base/kam_llama3_factorial_v1" --source "$base/kam_live_token_factorial_nov28_v1" \
  --work "$base/kam_evidence_loss_nov28_v1" --stage "$stage" \
  --geometry-stage "$geometry/geometry" \
  --geometry-manifest-sha256 4eaef35d5a7f9e58d333c2d6bed7111e8a1409009abacdda47ba38ff7ebe8c8e \
  --wire "$residual/short.wire.private.json" \
  --geometry-protocol "$geometry/code/wikisql_band_source_specificity/PROTOCOL.md" \
  --protocol code/wikisql_fixed_route_donor/PROTOCOL.md \
  --development-receipt "$geometry/layer-band-development.safe.json" \
  --held-band-receipt held-band-confirmation.safe.json --edge-development-receipt "$band/edge-bundle.safe.json" \
  --archived-band-tape "$band/layer-band-$seed.private.json" --seed "$seed" \
  --overlay-stage "$original/overlay" --overlay-manifest-sha256 "$overlay_sha" \
  --calibrated-protocol code/wikisql_fixed_route_donor/CALIBRATED_CONTROL_PROTOCOL.md \
  --technical-stop-receipt fixed-route-donor.safe.json \
  --effect-protocol code/wikisql_fixed_route_donor/CALIBRATED_EFFECT_PROTOCOL.md \
  --dose-fidelity-receipt calibrated-fidelity.safe.json \
  --dose-canary-receipt calibrated-dose-canary.safe.json "${flags[@]}"

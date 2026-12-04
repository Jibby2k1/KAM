#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
phase=$2
geometry_sha=$3
cd "$stage"
[[ $(stat -c %a .) == 700 && $(stat -c %a geometry) == 700 ]]
sha256sum -c --quiet SOURCE.sha256 STOCK.sha256

runtime=/blue/uf-dsi/$USER
prior=$runtime/kam_oracle_address_value_v2
wiki=$runtime/kam_wikisql_strict_compact_v1
residual=$runtime/kam_wikisql_residual_patch_v1
preoption=$runtime/kam_wikisql_preoption_v2
edge=$runtime/kam_wikisql_edge_bundle_v1
band=$runtime/kam_wikisql_layer_band_dev_v1
held=$runtime/kam_wikisql_held_edge_v1
for reference in "$prior" "$wiki" "$residual" "$preoption" "$edge" "$band" "$held"; do
    (cd "$reference" && sha256sum -c --quiet SOURCE.sha256)
done
(cd "$preoption" && sha256sum -c --quiet NATIVE.sha256)
source_leaf=$held/replay/scripts/replay_inputs/wikisql_held_edge_source
export PYTHONPATH="$stage/code/wikisql_band_source_specificity:$band:$source_leaf:$edge:$preoption:$residual:$wiki:$prior:$prior/runtime/scripts:$prior/runtime"

module load pytorch/2.8.0
source "$runtime/venvs/kam/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

base=/blue/bala1s/$USER
seeds=(731201 731211 731221)
mode=()
case "$phase" in
    canary) index=0; mode+=(--canary) ;;
    full) index=${SLURM_ARRAY_TASK_ID:?}; [[ $index =~ ^[0-2]$ ]]; test -r stock-mass-canary-731201.safe.json ;;
    *) exit 2 ;;
esac
seed=${seeds[index]}
exec python -B code/wikisql_band_source_specificity/stock_mass.py --root "$base/kam_llama3_factorial_v1" \
  --source "$base/kam_live_token_factorial_nov28_v1" --work "$base/kam_evidence_loss_nov28_v1" \
  --stage "$stage" --geometry-stage "$stage/geometry" --geometry-manifest-sha256 "$geometry_sha" \
  --wire "$residual/short.wire.private.json" --protocol code/wikisql_band_source_specificity/PROTOCOL.md \
  --development-receipt layer-band-development.safe.json --edge-development-receipt "$band/edge-bundle.safe.json" \
  --archived-band-tape "$band/layer-band-$seed.private.json" --seed "$seed" "${mode[@]}"

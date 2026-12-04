#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
phase=$2
cd "$stage"
[[ $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256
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
(cd "$preoption" && sha256sum -c --quiet NATIVE.sha256)
export PYTHONPATH="$stage:$edge:$preoption:$residual:$wiki:$prior:$prior/runtime/scripts:$prior/runtime"

base=/blue/bala1s/$USER
seeds=(731201 731211 731221)
mode=()
case "$phase" in
    canary) index=0; mode+=(--canary); python -B fixture_band_flash.py ;;
    full) index=${SLURM_ARRAY_TASK_ID:?}; [[ $index =~ ^[0-2]$ ]]; test -r "$stage/layer-band-canary-731201.safe.json" ;;
    *) exit 2 ;;
esac
seed=${seeds[index]}
exec python -B band_flash.py --root "$base/kam_llama3_factorial_v1" \
    --source "$base/kam_live_token_factorial_nov28_v1" --work "$base/kam_evidence_loss_nov28_v1" \
    --layout-stage "$residual" --boundary-receipt "$preoption/preoption-boundary.safe.json" \
    --protocol "$stage/LAYER_BAND_LOCALIZATION.md" --development-receipt "$stage/edge-bundle.safe.json" \
    --public-held-gate "$stage/held-flash-edge.safe.json" --legacy-edge-reference "$edge/edge-bundle-$seed.private.json" \
    --stage "$stage" --seed "$seed" "${mode[@]}"

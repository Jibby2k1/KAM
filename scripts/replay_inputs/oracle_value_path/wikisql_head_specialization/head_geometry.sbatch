#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ $# != 2 || ( $2 != canary && $2 != full ) ]]; then
    printf 'Usage: %s STAGE {canary|full}\n' "$0" >&2
    exit 2
fi
phase=$2
cd -- "$1"
stage=$PWD
[[ -O . && $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256

runtime=/blue/uf-dsi/$USER
prior=$runtime/kam_oracle_address_value_v2
wiki=$runtime/kam_wikisql_strict_compact_v1
residual=$runtime/kam_wikisql_residual_patch_v1
preoption=$runtime/kam_wikisql_preoption_v2
edge=$runtime/kam_wikisql_edge_bundle_v1
band=$runtime/kam_wikisql_layer_band_dev_v1
held=$runtime/kam_wikisql_held_edge_v1
geometry=$runtime/kam_wikisql_band_source_specificity_v2
for source in "$prior" "$wiki" "$residual" "$preoption" "$edge" "$band" "$held" "$geometry"; do
    (cd "$source" && sha256sum -c --quiet SOURCE.sha256)
done
(cd "$preoption" && sha256sum -c --quiet NATIVE.sha256)
(cd "$geometry" && sha256sum -c --quiet STOCK.sha256)
source_leaf=$held/replay/scripts/replay_inputs/wikisql_held_edge_source
export PYTHONPATH="$stage:$geometry/code/wikisql_band_source_specificity:$band:$source_leaf:$edge:$preoption:$residual:$wiki:$prior:$prior/runtime/scripts:$prior/runtime"

module load pytorch/2.8.0
source "$runtime/venvs/kam/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

base=/blue/bala1s/$USER
seeds=(731201 731211 731221)
flags=()
canary=head-geometry-canary-${seeds[0]}.safe.json
case "$phase" in
    canary)
        [[ -z ${SLURM_ARRAY_TASK_ID:-} && ! -e CANARY.sha256 ]]
        index=0
        flags+=(--canary)
        python -B fixture_head_geometry.py
        ;;
    full)
        index=${SLURM_ARRAY_TASK_ID:?}
        [[ $index =~ ^[0-2]$ && -f $canary && ! -L $canary ]]
        sha256sum -c --quiet CANARY.sha256
        ;;
esac
seed=${seeds[index]}
python -B run_head_geometry.py --root "$base/kam_llama3_factorial_v1" \
  --source "$base/kam_live_token_factorial_nov28_v1" --work "$base/kam_evidence_loss_nov28_v1" \
  --stage "$stage" --geometry-stage "$geometry/geometry" \
  --geometry-manifest-sha256 4eaef35d5a7f9e58d333c2d6bed7111e8a1409009abacdda47ba38ff7ebe8c8e \
  --wire "$residual/short.wire.private.json" --protocol "$geometry/code/wikisql_band_source_specificity/PROTOCOL.md" \
  --head-protocol PROSPECTIVE.md --held-half-receipt held-half-confirmation.safe.json \
  --development-receipt "$geometry/layer-band-development.safe.json" \
  --edge-development-receipt "$band/edge-bundle.safe.json" \
  --archived-band-tape "$band/layer-band-$seed.private.json" --seed "$seed" "${flags[@]}"

if [[ $phase == canary ]]; then
    temporary=$(mktemp .head-geometry-canary.XXXXXX)
    trap 'rm -f -- "$temporary"' EXIT
    sha256sum "$canary" SOURCE.sha256 > "$temporary"
    ln -- "$temporary" CANARY.sha256
fi

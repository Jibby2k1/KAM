#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
phase=$2
handoff_sha=$3
prefix_sha=$4
cd "$stage"
[[ $(stat -c %a .) == 700 && $(stat -c %a handoff) == 700 ]]
[[ ! -e handoff/owner && ! -L handoff/owner ]]
sha256sum -c --quiet SOURCE.sha256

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
export PYTHONPATH="$stage:$band:$source_leaf:$edge:$preoption:$residual:$wiki:$prior:$prior/runtime/scripts:$prior/runtime"

module load pytorch/2.8.0
source "$runtime/venvs/kam/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

base=/blue/bala1s/$USER
seeds=(731201 731211 731221)
mode=()
case "$phase" in
    canary) index=0; mode+=(--canary) ;;
    full) index=${SLURM_ARRAY_TASK_ID:?}; [[ $index =~ ^[0-2]$ ]]; test -r held-band-canary-731201.safe.json ;;
    *) exit 2 ;;
esac
protocol_sha=8c669c52e9132d3966d2065a4ecddc861835b339d1bcadff83974b38a41247bb
exec python -B held_band.py --root "$base/kam_llama3_factorial_v1" \
  --source "$base/kam_live_token_factorial_nov28_v1" --work "$base/kam_evidence_loss_nov28_v1" \
  --stage "$stage" --handoff "$stage/handoff" --handoff-sha256 "$handoff_sha" --prefix-manifest-sha256 "$prefix_sha" \
  --protocol "$stage/CONFIRMATION_PROTOCOL.md" --protocol-sha256 "$protocol_sha" \
  --parent-prospect "$band/LAYER_BAND_LOCALIZATION.md" --development-receipt "$stage/layer-band-development.safe.json" \
  --edge-development-receipt "$band/edge-bundle.safe.json" --seed "${seeds[index]}" "${mode[@]}"

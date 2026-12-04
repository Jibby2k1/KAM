#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
phase=$2
handoff=$3
handoff_sha=$4
protocol_sha=$5
cd "$stage"
stage_permissions=$(stat -c %a .)
handoff_permissions=$(stat -c %a "$handoff")
[[ ${stage_permissions: -3} == 700 && ${handoff_permissions: -3} == 700 ]]
[[ ! -e "$handoff/owner" && ! -L "$handoff/owner" ]]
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
source_leaf="$stage/replay/scripts/replay_inputs/wikisql_held_edge_source"
export PYTHONPATH="$source_leaf:$edge:$preoption:$residual:$wiki:$prior:$prior/runtime/scripts:$prior/runtime"

base=/blue/bala1s/$USER
seeds=(731201 731211 731221)
mode=()
case "$phase" in
    canary) index=0; mode+=(--canary) ;;
    full) index=${SLURM_ARRAY_TASK_ID:?}; [[ $index =~ ^[0-2]$ ]]; test -r "$stage/held-flash-canary-731201.safe.json" ;;
    *) exit 2 ;;
esac
exec python -B "$source_leaf/held_flash.py" --root "$base/kam_llama3_factorial_v1" \
    --source "$base/kam_live_token_factorial_nov28_v1" --work "$base/kam_evidence_loss_nov28_v1" \
    --handoff "$handoff" --handoff-sha256 "$handoff_sha" --protocol "$stage/HELD_PROTOCOL.md" \
    --protocol-sha256 "$protocol_sha" --development-receipt "$stage/development-edge-bundle.safe.json" \
    --stage "$stage" --seed "${seeds[index]}" "${mode[@]}"

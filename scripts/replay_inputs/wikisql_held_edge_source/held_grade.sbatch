#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
owner_handoff=$2
handoff_sha=$3
receipts_sha=$4
cd "$stage"
[[ $(stat -c %a .) =~ (^|[0-7])700$ && $(stat -c %a "$owner_handoff") =~ (^|[0-7])700$ ]]
test -r "$owner_handoff/owner/world-orientation.private.json"
test ! -e "$stage/handoff/owner"
sha256sum -c --quiet SOURCE.sha256
sha256sum -c --quiet GRADER.sha256
printf '%s  held-score-receipts.sha256\n' "$receipts_sha" | sha256sum -c --quiet
sha256sum -c --quiet held-score-receipts.sha256

module load pytorch/2.8.0
source "/blue/uf-dsi/$USER/venvs/kam/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

prior=/blue/uf-dsi/$USER/kam_oracle_address_value_v2
wiki=/blue/uf-dsi/$USER/kam_wikisql_strict_compact_v1
residual=/blue/uf-dsi/$USER/kam_wikisql_residual_patch_v1
preoption=/blue/uf-dsi/$USER/kam_wikisql_preoption_v2
edge=/blue/uf-dsi/$USER/kam_wikisql_edge_bundle_v1
(cd "$edge" && sha256sum -c --quiet SOURCE.sha256 REDUCER.sha256)
leaf="$stage/replay/scripts/replay_inputs/wikisql_held_edge_source"
export PYTHONPATH="$leaf:$edge:$preoption:$residual:$wiki:$prior:$prior/runtime/scripts:$prior/runtime"

pins=()
for seed in 731201 731211 731221; do
    tape="held-flash-$seed/held-flash-$seed.private.json"
    digest=$(awk -v tape="$tape" '$2 == tape { print $1 }' held-score-receipts.sha256)
    [[ $digest =~ ^[0-9a-f]{64}$ ]]
    pins+=(--tape-sha256 "$seed=$digest")
done
exec python -B "$leaf/reduce_held_edge.py" --stage "$stage" --out "$stage/held-flash-edge.safe.json" \
    --handoff "$owner_handoff" --handoff-sha256 "$handoff_sha" "${pins[@]}"

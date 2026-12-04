#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
owner=$2
stock_array=$3
canary_sha=$4
tape_sha=$5
[[ "$stock_array" =~ ^[0-9]+$ ]]
cd "$stage"
[[ $(stat -c %a .) == 700 && $(stat -c %a "$owner") == 700 ]]
[[ ! -e handoff/owner && ! -L handoff/owner ]]
sha256sum -c --quiet SOURCE.sha256 OWNER.sha256
test "$(sha256sum triad-stock-tapes.sha256 | cut -d " " -f1)" = "$tape_sha"
sha256sum -c --quiet triad-stock-tapes.sha256

runtime=/blue/uf-dsi/$USER
band=$runtime/kam_wikisql_layer_band_dev_v1
held=$runtime/kam_wikisql_held_edge_v1
wiki=$runtime/kam_wikisql_strict_compact_v1
preoption=$runtime/kam_wikisql_preoption_v2
edge=$runtime/kam_wikisql_edge_bundle_v1
for reference in "$band" "$held" "$wiki" "$preoption" "$edge"; do
    (cd "$reference" && sha256sum -c --quiet SOURCE.sha256)
done
(cd "$band" && sha256sum -c --quiet GRADER.sha256)
jobs=()
accounting=$(sacct --allocations --noheader --parsable2 -j "$stock_array" -o JobIDRaw,JobID,Account,State,ExitCode)
while IFS='|' read -r raw logical account state code; do
    if [[ "$logical" =~ ^${stock_array}_([0-2])$ ]]; then
        index=${BASH_REMATCH[1]}
        [[ "$raw" =~ ^[0-9]+$ && "$account" == uf-sps && "$state" == COMPLETED && "$code" == 0:0 ]]
        [[ -z ${jobs[index]+defined} ]]
        jobs[index]=$raw
    fi
done <<< "$accounting"
[[ ${#jobs[@]} == 3 ]]

source_leaf=$held/replay/scripts/replay_inputs/wikisql_held_edge_source
new_code=$stage/replay/scripts/replay_inputs/oracle_value_path/wikisql_three_fact_source
export PYTHONPATH="$new_code:$band:$source_leaf:$edge:$preoption:$wiki"
module load pytorch/2.8.0
source "$runtime/venvs/kam/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python -B "$new_code/reduce_triad_stock.py" --handoff "$owner" --stage "$stage" \
  --protocol "$new_code/STOCK_PROTOCOL.md" --development-receipt "$stage/layer-band-development.safe.json" \
  --edge-development-receipt "$band/edge-bundle.safe.json" \
  --canary "$stage/triad-stock-canary-731201.safe.json" --canary-sha256 "$canary_sha" \
  --tape-manifest "$stage/triad-stock-tapes.sha256" --tape-manifest-sha256 "$tape_sha" \
  --job-ids "${jobs[@]}" --out "$stage/triad-stock.safe.json"

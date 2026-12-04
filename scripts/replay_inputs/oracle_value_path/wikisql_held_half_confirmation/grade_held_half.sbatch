#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
owner=$2
handoff_sha=$3
prefix_sha=$4
pages_sha=$5
worker_array=$6
[[ "$worker_array" =~ ^[0-9]+$ ]]
cd "$stage"
[[ $(stat -c %a .) == 700 && $(stat -c %a "$owner") == 700 ]]
[[ ! -e handoff/owner && ! -L handoff/owner ]]
sha256sum -c --quiet SOURCE.sha256 OWNER.sha256
test "$(sha256sum half-worker-pages.sha256 | cut -d " " -f1)" = "$pages_sha"
sha256sum -c --quiet half-worker-pages.sha256

runtime=/blue/uf-dsi/$USER
parent=$runtime/kam_wikisql_held_band_confirmation_v1
band=$runtime/kam_wikisql_layer_band_dev_v1
held=$runtime/kam_wikisql_held_edge_v1
wiki=$runtime/kam_wikisql_strict_compact_v1
preoption=$runtime/kam_wikisql_preoption_v2
edge=$runtime/kam_wikisql_edge_bundle_v1
for reference in "$parent" "$band" "$held" "$wiki" "$preoption" "$edge"; do
    (cd "$reference" && sha256sum -c --quiet SOURCE.sha256)
done
(cd "$parent" && sha256sum -c --quiet GRADER.sha256)
(cd "$band" && sha256sum -c --quiet GRADER.sha256)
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

new_code=$stage/replay/scripts/replay_inputs/oracle_value_path/wikisql_held_half_confirmation
source_leaf=$held/replay/scripts/replay_inputs/wikisql_held_edge_source
export PYTHONPATH="$new_code:$parent:$band:$source_leaf:$edge:$preoption:$wiki"
module load pytorch/2.8.0
source "$runtime/venvs/kam/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python -B "$new_code/reduce_held_half.py" --handoff "$owner" --handoff-sha256 "$handoff_sha" \
  --stage "$stage" --protocol "$new_code/CONFIRMATION_PROTOCOL.md" \
  --protocol-sha256 b544ee0dd5db0ff87fba6ddb0aef952dd6eaf94876e59ba9850cd07183abceef \
  --prefix-manifest-sha256 "$prefix_sha" --nomination-receipt "$stage/layer-band-development.safe.json" \
  --half-development-receipt "$stage/half-band-development.safe.json" --held-parent-confirmation "$stage/prior-held-band.safe.json" \
  --page-manifest "$stage/half-worker-pages.sha256" --page-manifest-sha256 "$pages_sha" \
  --job-ids "${jobs[@]}" --out "$stage/held-half-confirmation.safe.json"

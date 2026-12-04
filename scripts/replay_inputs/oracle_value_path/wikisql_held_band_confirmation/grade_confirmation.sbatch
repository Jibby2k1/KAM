#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
owner_handoff=$2
handoff_sha=$3
prefix_sha=$4
page_manifest_sha=$5
cd "$stage"
[[ $(stat -c %a .) == 700 && $(stat -c %a "$owner_handoff") == 700 ]]
[[ ! -e handoff/owner && ! -L handoff/owner ]]
sha256sum -c --quiet SOURCE.sha256 GRADER.sha256
test ! -e held-band-confirmation.safe.json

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
(cd "$band" && sha256sum -c --quiet GRADER.sha256)
(cd "$preoption" && sha256sum -c --quiet NATIVE.sha256)
source_leaf=$held/replay/scripts/replay_inputs/wikisql_held_edge_source
export PYTHONPATH="$stage:$band:$source_leaf:$edge:$preoption:$residual:$wiki:$prior:$prior/runtime/scripts:$prior/runtime"

module load pytorch/2.8.0
source "$runtime/venvs/kam/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
exec python -B reduce_confirmation.py --handoff "$owner_handoff" --handoff-sha256 "$handoff_sha" \
  --stage "$stage" --prefix-manifest-sha256 "$prefix_sha" \
  --protocol CONFIRMATION_PROTOCOL.md --protocol-sha256 8c669c52e9132d3966d2065a4ecddc861835b339d1bcadff83974b38a41247bb \
  --nomination-receipt layer-band-development.safe.json --page-manifest score-pages.sha256 \
  --page-manifest-sha256 "$page_manifest_sha" --out "$stage/held-band-confirmation.safe.json"

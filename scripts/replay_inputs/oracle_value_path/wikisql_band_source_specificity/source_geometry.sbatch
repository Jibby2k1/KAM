#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
cd "$stage"
[[ $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256
mkdir -m 700 geometry
chmod g-s geometry

runtime=/blue/uf-dsi/$USER
prior=$runtime/kam_oracle_address_value_v2
wiki=$runtime/kam_wikisql_strict_compact_v1
residual=$runtime/kam_wikisql_residual_patch_v1
preoption=$runtime/kam_wikisql_preoption_v2
edge=$runtime/kam_wikisql_edge_bundle_v1
for reference in "$prior" "$wiki" "$residual" "$preoption" "$edge"; do
    (cd "$reference" && sha256sum -c --quiet SOURCE.sha256)
done
(cd "$preoption" && sha256sum -c --quiet NATIVE.sha256)
export PYTHONPATH="$edge:$preoption:$residual:$wiki:$prior:$prior/runtime/scripts:$prior/runtime"

module load pytorch/2.8.0
source "$runtime/venvs/kam/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
exec python -B code/wikisql_band_source_specificity/source_geometry.py \
  --layout-stage "$residual" --boundary-receipt "$preoption/preoption-boundary.safe.json" \
  --tokenizer "/blue/bala1s/$USER/kam_llama3_factorial_v1/model/tokenizer.json" \
  --development-receipt layer-band-development.safe.json --out geometry

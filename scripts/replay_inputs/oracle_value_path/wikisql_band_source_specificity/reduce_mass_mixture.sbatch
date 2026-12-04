#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
stock_stage=$2
name=$3
[[ "$name" =~ ^mass-mixture(-repeat)?\.safe\.json$ ]]
cd "$stage"
[[ $(stat -c %a .) == 700 ]]
sha256sum -c --quiet MIXTURE.sha256

runtime=/blue/uf-dsi/$USER
band=$runtime/kam_wikisql_layer_band_dev_v1
(cd "$band" && sha256sum -c --quiet SOURCE.sha256 GRADER.sha256)
export PYTHONPATH="$stage/code/wikisql_band_source_specificity:$band"
module load pytorch/2.8.0
source "$runtime/venvs/kam/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

exec python -B code/wikisql_band_source_specificity/reduce_mass_mixture.py \
  --stock-stage "$stock_stage" --edge-development-receipt "$band/edge-bundle.safe.json" \
  --out "$stage/$name"

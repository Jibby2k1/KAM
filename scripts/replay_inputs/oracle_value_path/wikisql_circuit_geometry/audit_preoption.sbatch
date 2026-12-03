#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
cd "$stage"
[[ $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256
module load pytorch/2.8.0
source "/blue/uf-dsi/$USER/venvs/kam/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

prior=/blue/uf-dsi/$USER/kam_oracle_address_value_v2
wiki=/blue/uf-dsi/$USER/kam_wikisql_strict_compact_v1
residual=/blue/uf-dsi/$USER/kam_wikisql_residual_patch_v1
for reference in "$prior" "$wiki" "$residual"; do
    (cd "$reference" && sha256sum -c --quiet SOURCE.sha256)
done
export PYTHONPATH="$stage:$residual:$wiki:$prior:$prior/runtime/scripts:$prior/runtime"
tokenizer=/blue/bala1s/$USER/kam_llama3_factorial_v1/model/tokenizer.json
exec python -B audit_preoption.py --source "$residual" --stage "$stage" --tokenizer "$tokenizer"

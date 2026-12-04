#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
cd "$stage"
[[ $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256
test ! -e cross-fit-operator.safe.json

prior=/blue/uf-dsi/$USER/kam_wikisql_parameter_cpu_v1
(cd "$prior" && sha256sum -c --quiet SOURCE.sha256)
module load pytorch/2.8.0
source "/blue/uf-dsi/$USER/venvs/kam/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$prior"

base=/blue/bala1s/$USER
exec python -B cross_fit_operator_geometry.py \
  --source "$base/kam_live_token_factorial_nov28_v1" \
  --work "$base/kam_evidence_loss_nov28_v1" \
  --protocol CROSS_FIT_OPERATOR_PROSPECT.md \
  --out cross-fit-operator.safe.json --threads 1

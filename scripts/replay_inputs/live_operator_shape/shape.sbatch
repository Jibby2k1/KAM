#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE
stage=$SLURM_SUBMIT_DIR
result_dir="$stage/run-${SLURM_ARRAY_TASK_ID:?}"
source_sha=${1:?}
protocol_sha=${2:?}
[[ "$source_sha" =~ ^[a-f0-9]{64}$ && "$protocol_sha" =~ ^[a-f0-9]{64}$ ]]
cd "$stage"
printf '%s  %s\n' "$source_sha" SOURCE.sha256 "$protocol_sha" PROTOCOL.md | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
mkdir -m 700 "$result_dir"
chmod g-s "$result_dir"
module load pytorch/2.8.0
source /blue/uf-dsi/$USER/venvs/kam/bin/activate
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONPATH="$stage"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -BWerror "$stage/fixture_live_operator_shape.py"
python -B "$stage/live_operator_shape.py" --work /blue/bala1s/$USER/kam_live_token_factorial_nov28_v1 \
  --fit-authority "$stage/fit-authority.json" --protocol "$stage/PROTOCOL.md" --protocol-sha256 "$protocol_sha" \
  --out "$result_dir/operator-shape.safe.json"
sha256sum "$result_dir/operator-shape.safe.json"

#!/bin/bash
set -euo pipefail
umask 077
[[ $# == 1 && "$1" =~ ^[a-f0-9]{64}$ ]]
stage=${SLURM_SUBMIT_DIR:?}
job=${SLURM_JOB_ID:?}
[[ "$job" =~ ^[0-9]+$ ]]
runtime=/blue/uf-dsi/$USER
protocol_pin=8b69030a5af2f64367fccea6e1c9757663a3536cfd475fcdb85296e64180405b
hotpot=$runtime/kam_hotpot_neighbor_recurrence_v1/projection-54144643
twowiki=$runtime/kam_twowiki_neighbor_replication_v1/projection-54146615
cd "$stage"
printf '%s  %s\n' "$1" SOURCE.sha256 "$protocol_pin" PROTOCOL.md | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
source "$runtime/venvs/kam/bin/activate"
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONPATH="$stage/authority"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
release=$stage/release-$job
mkdir -m 700 "$release"
exec python -B -W error "$stage/grade_h0.py" --hotpot-projection "$hotpot" --twowiki-projection "$twowiki" \
  --authority "$stage/authority" --protocol "$stage/PROTOCOL.md" --protocol-sha256 "$protocol_pin" \
  --out "$release/held-profile-h0.safe.json"

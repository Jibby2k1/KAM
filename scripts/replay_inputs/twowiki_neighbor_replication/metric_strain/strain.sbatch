#!/bin/bash
set -euo pipefail
umask 077
[[ $# == 1 && "$1" =~ ^[a-f0-9]{64}$ ]]
stage=$SLURM_SUBMIT_DIR
runtime=/blue/uf-dsi/$USER
archive=$runtime/kam_twowiki_neighbor_replication_v1
projection=$archive/projection-54146615
archive_pin=da9182b112e81753b03dc9fea4868de5c9f19129ee4c1acd2abf94acc7e89913
protocol_pin=33d14e643f9d33a478f35a8fa7bfdaa71e04bd04de051c4b042a708c5e24f874
cd "$stage"
printf '%s  %s\n' "$1" SOURCE.sha256 "$archive_pin" "$archive/SOURCE.sha256" \
  "$protocol_pin" PROTOCOL.md | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
(cd "$archive" && sha256sum --strict --quiet -c SOURCE.sha256)
source "$runtime/venvs/kam/bin/activate"
unset PYTHONHOME PYTHONOPTIMIZE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONPATH="$stage:$archive"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -W error "$stage/fixture_twowiki_strain.py"
exec python -B "$stage/grade_twowiki_strain.py" --protocol "$stage/PROTOCOL.md" --protocol-sha256 "$protocol_pin" \
  --recurrence "$stage/recurrence.safe.json" --projection "$projection" --out "$stage/strain-$SLURM_JOB_ID.safe.json"

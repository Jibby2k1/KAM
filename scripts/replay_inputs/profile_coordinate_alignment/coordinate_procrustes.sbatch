#!/bin/bash
set -euo pipefail
umask 077
[[ $# == 2 && "$1" =~ ^[a-f0-9]{64}$ && "$2" =~ ^[a-f0-9]{64}$ ]]
[[ "$2" == ad7bc944fbdbc18dd9af1daf2a77b8f0dd48f175774a957cdf2667f949e2dcdd ]]
stage=${SLURM_SUBMIT_DIR:?}
job=${SLURM_JOB_ID:?}
[[ "$job" =~ ^[0-9]+$ ]]
for allocation in "${SLURM_JOB_GPUS:-}" "${SLURM_STEP_GPUS:-}"; do
  [[ -z "$allocation" ]]
done
for count in "${SLURM_GPUS_ON_NODE:-}" "${SLURM_GPUS:-}" "${SLURM_GPUS_PER_NODE:-}" "${SLURM_GPUS_PER_TASK:-}"; do
  [[ -z "$count" || "$count" == 0 ]]
done
runtime=/blue/uf-dsi/$USER
hotpot=$runtime/kam_hotpot_neighbor_recurrence_v1/projection-54144643
twowiki=$runtime/kam_twowiki_neighbor_replication_v1/projection-54146615
cd "$stage"
printf '%s  %s\n' "$1" SOURCE.sha256 "$2" PROTOCOL.md | sha256sum --strict --quiet -c
# The manifest check authenticates the verifier before it runs.
sha256sum --strict --quiet -c <(grep -E '^[a-f0-9]{64}  stage_contract\.py$' SOURCE.sha256)
source "$runtime/venvs/kam/bin/activate"
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -I -B -W error "$stage/stage_contract.py" "$stage" "$1" "$2"
export PYTHONPATH="$stage/authority"
release=$stage/release-$job
mkdir -m 700 "$release"
exec python -B -W error "$stage/grade_coordinate_procrustes.py" --stage "$stage" --stage-sha256 "$1" \
  --hotpot-projection "$hotpot" --twowiki-projection "$twowiki" --protocol-sha256 "$2" \
  --out "$release/held-coordinate-procrustes.safe.json"

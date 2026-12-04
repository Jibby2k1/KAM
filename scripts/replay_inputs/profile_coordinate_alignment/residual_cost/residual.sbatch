#!/bin/bash
set -euo pipefail
umask 077
[[ $# == 2 && "$1" =~ ^[a-f0-9]{64}$ && "$2" == a31d68a31b065983e98209389a3b837de18a14c1ae5245d818aad17e91a77e24 ]]
stage=${SLURM_SUBMIT_DIR:?}
base=/blue/uf-dsi/$USER
prior=$base/kam_held_profile_procrustes_v1
job=${SLURM_JOB_ID:?}
[[ "$job" =~ ^[1-9][0-9]*$ && ${SLURM_JOB_PARTITION:?} == hpg-default && ${SLURM_JOB_ACCOUNT:?} == uf-dsi ]]
[[ -d "$stage" && ! -L "$stage" && -O "$stage" && $(stat -c '%a' "$stage") == 700 ]]
cd "$stage"
printf '%s  %s\n' "$1" SOURCE.sha256 "$2" PROSPECT.md | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
source "$base/venvs/kam/bin/activate"
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
release="$stage/release-$job"
mkdir -m 700 "$release"
chmod g-s "$release"
exec python -I -B -W error "$stage/run_procrustes_residuals.py" --stage "$stage" --stage-sha256 "$1" \
  --prospect-sha256 "$2" --prior-stage "$prior" \
  --published "$prior/release-54159646/held-coordinate-procrustes.safe.json" \
  --hotpot-projection "$base/kam_hotpot_neighbor_recurrence_v1/projection-54144643" \
  --twowiki-projection "$base/kam_twowiki_neighbor_replication_v1/projection-54146615" \
  --out "$release/held-alignment-residuals.safe.json"

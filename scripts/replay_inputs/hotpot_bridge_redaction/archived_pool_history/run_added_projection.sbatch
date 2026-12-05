#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
[[ $# == 1 && "${SLURM_JOB_ACCOUNT:?}" == uf-dsi && "${SLURM_JOB_PARTITION:?}" == hpg-default ]]
[[ -z "${SLURM_JOB_GPUS:-}" && "${SLURM_JOB_ID:?}" =~ ^[1-9][0-9]*$ ]]
base=/blue/uf-dsi/$USER
stage=${SLURM_SUBMIT_DIR:?}
index=/blue/bala1s/$USER/kam_nonlinear_natural/fullwiki_native_v1
[[ "$stage" == "$base"/kam_hotpot_published_added_history_v1.* ]]
cd "$stage"
for d in "$stage" "$stage/logs" "$stage/results"; do
    [[ -d "$d" && ! -L "$d" && -O "$d" && "$(stat -c %a "$d")" == 700 ]]
done
printf '%s  %s\n' "$1" SOURCE.sha256 | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
source "$base/venvs/kam/bin/activate"
export PYTHONPATH="$stage" PYTHONHASHSEED=0 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ARROW_NUM_THREADS=1
python -B fixture_base_projection.py >&2
out="$stage/results/projection-$SLURM_JOB_ID"
mkdir -m 700 "$out"
exec python -B project_added_history.py --archives "$stage/archives" --index "$index" \
    --inventory "$stage/added-pools.safe.json" --out "$out" \
    --base-projection "$base/kam_hotpot_published_base_history_v1.fOLGgBIu/results/projection-54296899"

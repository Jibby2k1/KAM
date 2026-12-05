#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
[[ $# == 2 && "${SLURM_JOB_ACCOUNT:?}" == uf-dsi && "${SLURM_JOB_PARTITION:?}" == hpg-default ]]
[[ -z "${SLURM_JOB_GPUS:-}" && "${SLURM_JOB_ID:?}" =~ ^[1-9][0-9]*$ ]]
base=/blue/uf-dsi/$USER
stage=${SLURM_SUBMIT_DIR:?}
[[ "$stage" == "$base"/kam_hotpot_rank_article_join_v1.* ]]
cd "$stage"
for d in "$stage" "$stage/authority" "$stage/logs" "$stage/results"; do
    [[ -d "$d" && ! -L "$d" && -O "$d" && "$(stat -c %a "$d")" == 700 ]]
done
rank="$base/kam_hotpot_finite_rank_history_v1.RVMhyeua"
printf '%s  %s\n' "$1" SOURCE.sha256 "$2" authority/rank-jobs.safe.json \
    629655dd6222a06a2b792cc61994a819a08066dda99ca5dc8e482f8d9feb0c1d "$rank/SOURCE.sha256" \
    | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
(cd "$rank" && sha256sum --strict --quiet -c SOURCE.sha256)
source "$base/venvs/kam/bin/activate"
export PYTHONPATH="$stage" PYTHONHASHSEED=0 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ARROW_NUM_THREADS=1
python -B fixture_project.py >&2
out="$stage/results/projection-$SLURM_JOB_ID"
mkdir -m 700 "$out"
exec python -B project_rank_history.py --root "/blue/bala1s/$USER/kam_nonlinear_natural" \
    --rank-stage "$rank" --registry authority/rank-jobs.safe.json --registry-sha "$2" --out "$out"

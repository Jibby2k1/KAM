#!/bin/bash
#SBATCH --job-name=kam-nq-signed-disturbance
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH

[[ $# == 5 ]]
manifest=$1
wrapper=$2
prior_job=$3
prior_pin=$4
jobs_pin=$5
for pin in "$manifest" "$wrapper" "$prior_pin" "$jobs_pin"; do [[ "$pin" =~ ^[0-9a-f]{64}$ ]]; done
[[ "$prior_job" =~ ^[1-9][0-9]*$ && "${SLURM_JOB_ID:?}" =~ ^[1-9][0-9]*$ ]]
[[ "${SLURM_JOB_PARTITION:?}" == hpg-default && "${SLURM_JOB_ACCOUNT:?}" == uf-dsi && -z "${SLURM_JOB_GPUS:-}" ]]
base=/blue/uf-dsi/$USER
stage=${SLURM_SUBMIT_DIR:?}
[[ "$stage" == "$base"/kam_nq_protected_signed_diagnostic_v1.*/source ]]
root=$(dirname "$stage")
owner=$base/kam_nq_evidence_specific_weight_grade_v1.yamjPyKs
score=$base/kam_nq_nuisance_weight_dose_native_v1
old=$base/kam_same_rank_native_generated_v1/source
physical=$base/kam_nq_evidence_specific_weight_dose_v1/results/physics-54273233
source_role=$base/kam_nq_nuisance_evaluation_materialization_v1/results/materialized-54279099
jobs=$score/logs/evaluation-control-54279099/evaluation-jobs.safe.json
prior=$owner/results/grade-$prior_job.safe.json
for directory in "$root" "$stage" "$root/results" "$owner" "$owner/results" "$score"; do
    [[ -d "$directory" && -O "$directory" && ! -L "$directory" && "$(stat -c '%a' "$directory")" == 700 ]]
done
cd "$stage"
printf '%s  %s\n' "$manifest" SOURCE.sha256 "$wrapper" signed_grade.sbatch \
    "$prior_pin" "$prior" "$jobs_pin" "$jobs" \
    fdc964c5d722d3275412d128fe94ab963bd3eef890d0dbe128eb54e5dc95771d "$owner/GRADE.sha256" \
    8a78fa07cc83539a95ba44f55c788a282e961d9f981951c25f63b5c43ecc4118 "$score/SCORE.sha256" \
    | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
(cd "$owner" && sha256sum --strict --quiet -c GRADE.sha256)
(cd "$score" && sha256sum --strict --quiet -c SCORE.sha256)
module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$owner:$score"
python -BWerror fixture_signed_disturbance.py >&2
exec python -BWerror run_signed_grade.py --stage-manifest "$stage/SOURCE.sha256" --stage-sha256 "$manifest" \
    --owner-grade-root "$owner" --grade-receipt "$prior" --grade-receipt-sha256 "$prior_pin" \
    --jobs "$jobs" --jobs-sha256 "$jobs_pin" --score-stage "$score" \
    --fit-authority "$old/scripts/replay_inputs/live_token_fit_loss/fit-authority.json" \
    --physics "$physical/execution.safe.json" --materialization-root "$source_role" \
    --out "$root/results/signed-$SLURM_JOB_ID.safe.json"

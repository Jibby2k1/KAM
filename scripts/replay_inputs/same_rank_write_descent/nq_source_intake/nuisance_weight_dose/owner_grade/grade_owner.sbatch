#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
is_pin() { [[ "$1" =~ ^[a-f0-9]{64}$ ]]; }
private_dir() { [[ -d "$1" && -O "$1" && ! -L "$1" && "$(stat -c "%a" "$1")" =~ ^2?700$ ]]; }

[[ $# == 7 && "${SLURM_JOB_PARTITION:?}" == hpg-default && "${SLURM_JOB_ACCOUNT:?}" == uf-dsi &&
   "${SLURM_JOB_ID:?}" =~ ^[1-9][0-9]*$ && -z "${SLURM_JOB_GPUS:-}" ]]
grade_pin=$1
wrapper_pin=$2
jobs_pin=$3
score_stage=$4
engineering_root=$5
material_root=$6
physics=$7
for pin in "$grade_pin" "$wrapper_pin" "$jobs_pin"; do is_pin "$pin"; done

base=/blue/uf-dsi/$USER
stage=${SLURM_SUBMIT_DIR:?}
[[ "$stage" == "$base"/kam_nq_evidence_specific_weight_grade_v1.* && "$score_stage" == "$base"/* &&
   "$engineering_root" == "$base"/*/results && "$material_root" == "$base"/*/materialized-* &&
   "$(basename "$physics")" == execution.safe.json && "$(basename "$(dirname "$physics")")" == physics-54273233 ]]
for dir in "$stage" "$stage/authority" "$stage/results" "$score_stage" "$engineering_root" "$material_root"; do
    private_dir "$dir"
done
old="$base/kam_same_rank_native_generated_v1/source"
fit_authority="$old/scripts/replay_inputs/live_token_fit_loss/fit-authority.json"
jobs="$stage/authority/evaluation-jobs.safe.json"
cd "$stage"
printf '%s  %s\n' "$grade_pin" GRADE.sha256 "$wrapper_pin" grade_owner.sbatch "$jobs_pin" "$jobs" \
  8a78fa07cc83539a95ba44f55c788a282e961d9f981951c25f63b5c43ecc4118 "$score_stage/SCORE.sha256" \
  e4b03102282f43262267085eb3c488391370216b5565f981545dbe6d9a6d6477 "$fit_authority" \
  644f9c5ee94f28d8f6ba810d17812b2352b10db1e0e1539978a584b771fcc096 "$physics" \
  | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c GRADE.sha256
(cd "$score_stage" && sha256sum --strict --quiet -c SCORE.sha256)

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$score_stage"
python -BWerror fixture_grade_evidence_specific.py >&2
python -BWerror fixture_grade_owner.py >&2
exec python -BWerror grade_owner.py --grade-manifest "$stage/GRADE.sha256" --grade-sha256 "$grade_pin" \
  --jobs "$jobs" --jobs-sha256 "$jobs_pin" --score-stage "$score_stage" --engineering-root "$engineering_root" \
  --materialization-root "$material_root" --physics "$physics" --fit-authority "$fit_authority" \
  --out "$stage/results/grade-$SLURM_JOB_ID.safe.json"

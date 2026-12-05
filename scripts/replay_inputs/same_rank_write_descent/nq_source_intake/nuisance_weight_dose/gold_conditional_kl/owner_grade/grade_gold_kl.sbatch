#!/bin/bash
#SBATCH --job-name=nq-gold-kl-grade
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH

[[ $# == 4 ]] || exit 2
[[ "${SLURM_JOB_PARTITION:?}" == hpg-default && "${SLURM_JOB_ACCOUNT:?}" == uf-dsi &&
   "${SLURM_JOB_ID:?}" =~ ^[1-9][0-9]*$ && -z "${SLURM_JOB_GPUS:-}" ]] || exit 2
grade_pin=$1
wrapper_pin=$2
jobs_pin=$3
native=$4
for pin in "$grade_pin" "$wrapper_pin" "$jobs_pin"; do
    [[ "$pin" =~ ^[0-9a-f]{64}$ ]] || exit 2
done

base=/blue/uf-dsi/$USER
stage=${SLURM_SUBMIT_DIR:?}
[[ "${stage%/*}" == "$base" && "${stage##*/}" =~ ^kam_nq_gold_conditional_kl_grade_v1\.[[:alnum:]]+$ ]] || exit 2
[[ "${native%/*}" == "$base" && "${native##*/}" =~ ^kam_nq_gold_conditional_kl_native_v1\.[[:alnum:]]+$ ]] || exit 2
physical_stage=$(realpath -e -- "$stage") || exit 2
physical_native=$(realpath -e -- "$native") || exit 2
[[ "$physical_stage" == "$stage" && "$physical_native" == "$native" ]] || exit 2
score=$base/kam_nq_nuisance_weight_dose_native_v1
prior=$base/kam_nq_evidence_specific_weight_grade_v1.yamjPyKs
fit=$base/kam_same_rank_native_generated_v1/source/scripts/replay_inputs/live_token_fit_loss/fit-authority.json
physics=$base/kam_nq_evidence_specific_weight_dose_v1/results/physics-54273233/execution.safe.json
jobs=$stage/authority/reread-jobs.safe.json
for directory in "$stage" "$stage/authority" "$stage/logs" "$stage/results" "$native" "$native/results" "$prior" "$score"; do
    [[ -d "$directory" && -O "$directory" && ! -L "$directory" && "$(stat -c %a "$directory")" =~ ^2?700$ ]] || exit 2
done
[[ -f "$jobs" && -O "$jobs" && ! -L "$jobs" && "$(stat -c %a "$jobs")" == 600 ]] || exit 2

native_pin=d8f2edfb8ec159376fa999688c68367cf72b66154aeee32b8fb9b4db0b31c8ba
cd -- "$stage"
printf '%s  %s\n' "$grade_pin" GRADE.sha256 "$wrapper_pin" grade_gold_kl.sbatch "$jobs_pin" "$jobs" \
    "$native_pin" "$native/SOURCE.sha256" \
    27eb31ac49db7cc8f6a00f1312dd73d27b592b3869510b3697dba424afe93b4e "$native/PROSPECT.md" \
    fdc964c5d722d3275412d128fe94ab963bd3eef890d0dbe128eb54e5dc95771d "$prior/GRADE.sha256" \
    6389f12c7902534d5826d89a4fa4d76076ca8fc38fbee33ceb296c830bcd8cb0 "$prior/results/grade-54279568.safe.json" \
    4f2bd9e99e9eb4173c49d23574746ef5a31d705323f4ffb53be61f00ec917118 "$prior/authority/evaluation-jobs.safe.json" \
    8a78fa07cc83539a95ba44f55c788a282e961d9f981951c25f63b5c43ecc4118 "$score/SCORE.sha256" \
    e4b03102282f43262267085eb3c488391370216b5565f981545dbe6d9a6d6477 "$fit" \
    644f9c5ee94f28d8f6ba810d17812b2352b10db1e0e1539978a584b771fcc096 "$physics" \
    | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c GRADE.sha256
(cd "$native" && sha256sum --strict --quiet -c SOURCE.sha256)
(cd "$prior" && sha256sum --strict --quiet -c GRADE.sha256)
(cd "$score" && sha256sum --strict --quiet -c SCORE.sha256)

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$native:$prior:$score"
python -BWerror fixture_reduce_gold_kl.py >&2
exec python -BWerror grade_gold_kl.py --grade-manifest "$stage/GRADE.sha256" --grade-sha256 "$grade_pin" \
    --native-stage "$native" --native-sha256 "$native_pin" --jobs "$jobs" --jobs-sha256 "$jobs_pin" \
    --out "$stage/results/gold-kl-grade-$SLURM_JOB_ID.safe.json"

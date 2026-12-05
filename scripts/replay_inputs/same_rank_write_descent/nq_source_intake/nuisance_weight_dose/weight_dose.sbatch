#!/bin/bash
#SBATCH --job-name=kam-nq-protected-weight-dose
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
is_pin() { [[ "$1" =~ ^[a-f0-9]{64}$ ]]; }
[[ "$#" == 3 && "${SLURM_JOB_PARTITION:?}" == hpg-default &&
   "${SLURM_JOB_ACCOUNT:?}" == uf-dsi && -z "${SLURM_JOB_GPUS:-}" ]]
is_pin "$1" && is_pin "$2" && is_pin "$3"
base="/blue/uf-dsi/$USER"
stage="$base/kam_nq_evidence_specific_weight_dose_v1"
basis="$base/kam_nq_evidence_specific_native_basis_v1"
fit="$base/kam_nq_write_native_learning_v1"
old="$base/kam_same_rank_native_generated_v1/source"
dose="$base/kam_nq_source_matched_dose_v1"
blend="$base/kam_nq_source_matched_dose_blend_v1"
[[ "$SLURM_SUBMIT_DIR" == "$stage" ]]
cd "$stage"
printf '%s  %s\n' "$1" SOURCE.sha256 "$2" PROSPECT.md "$3" authority/directions.safe.json \
    295ae3a4063b58bad2ca7b752076d8ba69bd452183548e9a02cfcd992aa756ea "$basis/SOURCE.sha256" \
    4d3c6393480686461b8f61b94012a22ab82637cdcbf9955e39f85ae9f3775e33 "$fit/TRAIN.sha256" \
    cd490c630a77a7ef5550bf3c19f0472cd155df5cc5af51e1fb2c1e445515b7d9 "$old/DEPLOY.sha256" \
    c6808f5ef45db3165b0a009e41f8faef3a5829bd8f0fda619a6268b0695c94ac "$dose/SOURCE.sha256" \
    7b4aa271ea0334b145300c245d3a772a8c3874b6978126eda35667ee5545bfdf "$blend/SOURCE.sha256" |
    sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
(cd "$basis" && sha256sum --strict --quiet -c SOURCE.sha256)
(cd "$fit" && sha256sum --strict --quiet -c TRAIN.sha256)
(cd "$old" && sha256sum --strict --quiet -c DEPLOY.sha256)
(cd "$dose" && sha256sum --strict --quiet -c SOURCE.sha256)
(cd "$blend" && sha256sum --strict --quiet -c SOURCE.sha256)
module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$stage:$fit:$blend:$dose:$old/scripts/replay_inputs/same_rank_write_descent:$old/scripts/replay_inputs/live_operator_shape:$old/scripts/replay_inputs/live_token_fit_loss:$old/scripts:$old"
python -BWerror fixture_weight_dose.py >&2
exec python -BWerror prepare_weight_dose.py --registry "$stage/authority/directions.safe.json" --registry-sha256 "$3" \
   --protocol "$stage/PROSPECT.md" --protocol-sha256 "$2" \
   --native-helper "$old/scripts/replay_inputs/wikisql_singleton_reader_stock/run_stock.py" \
   --model-root "/blue/bala1s/$USER/kam_llama3_factorial_v1" \
   --fit-work "/blue/bala1s/$USER/kam_live_token_factorial_nov28_v1" \
   --fit-authority "$old/scripts/replay_inputs/live_token_fit_loss/fit-authority.json" \
   --out "$stage/results/physics-$SLURM_JOB_ID"

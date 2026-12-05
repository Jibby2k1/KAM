#!/bin/bash
#SBATCH --job-name=kam-nq-evidence-gradient
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
is_pin() { [[ "$1" =~ ^[a-f0-9]{64}$ ]]; }
[[ "$#" == 4 && "$3" =~ ^7312(01|11|21)$ && "$4" =~ ^top4-(odd|silu)$ ]]
is_pin "$1" && is_pin "$2"
[[ "${SLURM_JOB_PARTITION:?}" == hpg-rtx6000 && "${SLURM_JOB_ACCOUNT:?}" =~ ^(joel\.harley|uf-dsi)$ &&
    "${SLURM_JOB_ID:?}" =~ ^[1-9][0-9]*$ ]]
base="/blue/uf-dsi/$USER"
stage="$base/kam_nq_evidence_specific_native_basis_v1"
results="$base/kam_nq_evidence_specific_native_basis_results_v1"
old="$base/kam_same_rank_native_generated_v1/source"
training="$base/kam_nq_write_native_learning_v1"
materialized="$base/kam_nq_write_learning_materialization_cpu_v1/results/materialized-54266860"
[[ "$SLURM_SUBMIT_DIR" == "$stage" ]]
for directory in "$stage" "$results" "$training" "$old" "$materialized"; do
    [[ -d "$directory" && -O "$directory" && ! -L "$directory" &&
       "$(stat -c '%a' "$directory")" =~ ^2?700$ ]]
done
cd "$stage"
printf '%s  %s\n' "$1" SOURCE.sha256 "$2" PROSPECT.md \
    4d3c6393480686461b8f61b94012a22ab82637cdcbf9955e39f85ae9f3775e33 "$training/TRAIN.sha256" \
    cd490c630a77a7ef5550bf3c19f0472cd155df5cc5af51e1fb2c1e445515b7d9 "$old/DEPLOY.sha256" |
    sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
(cd "$training" && sha256sum --strict --quiet -c TRAIN.sha256)
(cd "$old" && sha256sum --strict --quiet -c DEPLOY.sha256)
module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$stage:$training:$old/scripts/replay_inputs/same_rank_write_descent:$old/scripts/replay_inputs/live_operator_shape:$old/scripts/replay_inputs/live_token_fit_loss:$old/scripts:$old"
python -BWerror fixture_protected_direction.py >&2
exec python -BWerror run_protected_basis.py --seed "$3" --route "$4" \
   --materialization "$materialized/materialization.safe.json" --role-file "$materialized/basis/tokens.private.json" \
   --protocol "$stage/PROSPECT.md" --protocol-sha256 "$2" \
   --native-helper "$old/scripts/replay_inputs/wikisql_singleton_reader_stock/run_stock.py" \
   --model-root "/blue/bala1s/$USER/kam_llama3_factorial_v1" \
   --fit-work "/blue/bala1s/$USER/kam_live_token_factorial_nov28_v1" \
   --fit-authority "$old/scripts/replay_inputs/live_token_fit_loss/fit-authority.json" \
   --out "$results/directions-$3-$4-$SLURM_JOB_ID"

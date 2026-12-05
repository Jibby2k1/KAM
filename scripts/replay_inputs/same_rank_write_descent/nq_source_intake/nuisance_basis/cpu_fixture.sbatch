#!/bin/bash
#SBATCH --job-name=kam-nq-protected-basis-fixture
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
[[ "$#" == 1 && "$1" =~ ^[a-f0-9]{64}$ && "${SLURM_JOB_PARTITION:?}" == hpg-default &&
   "${SLURM_JOB_ACCOUNT:?}" == uf-dsi && -z "${SLURM_JOB_GPUS:-}" ]]
base="/blue/uf-dsi/$USER"
stage="$base/kam_nq_evidence_specific_native_basis_v1"
training="$base/kam_nq_write_native_learning_v1"
old="$base/kam_same_rank_native_generated_v1/source"
[[ "$SLURM_SUBMIT_DIR" == "$stage" ]]
cd "$stage"
printf '%s  %s\n' "$1" SOURCE.sha256 \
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
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$stage:$training:$old/scripts/replay_inputs/same_rank_write_descent:$old/scripts/replay_inputs/live_operator_shape:$old/scripts/replay_inputs/live_token_fit_loss:$old/scripts:$old"
python -BWerror fixture_protected_direction.py
python -BWerror - <<'PY'
import run_protected_basis
run_protected_basis.native_stage.verify_imports()
print("Protected-basis generated CPU and exact native import checks passed.")
PY

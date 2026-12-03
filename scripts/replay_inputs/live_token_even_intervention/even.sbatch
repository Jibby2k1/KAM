#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
cd "$stage"
[[ $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256
module load pytorch/2.8.0
source "/blue/uf-dsi/$USER/venvs/kam/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

base=/blue/bala1s/$USER
work=$base/kam_live_token_factorial_nov28_v1
model=$base/kam_llama3_factorial_v1
(cd "$work" && sha256sum -c --quiet "$stage/EVALUATOR.sha256")
export PYTHONPATH="$stage:$work:$model/runtime:$model/repo/scripts:$model/repo"
python -B fixture_even_intervention.py
seeds=(731201 731211 731221)
index=${SLURM_ARRAY_TASK_ID:?Missing array index}
[[ $index =~ ^[0-2]$ ]]
exec python -B run_even_development.py --root "$model" \
    --work "$work" --stage "$stage" --archive "$stage/outcomes.json.gz" --seed "${seeds[index]}"

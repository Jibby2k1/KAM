#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
cd "$stage"
[[ $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256
module load pytorch/2.8.0
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false

base=/blue/bala1s/$USER
work=$base/kam_live_token_factorial_nov28_v1
model=$base/kam_llama3_factorial_v1
prior=/blue/uf-dsi/$USER/kam_live_token_even_development_v2
(cd "$work" && sha256sum -c --quiet "$stage/EVALUATOR.sha256")
(cd "$prior" && sha256sum -c --quiet SOURCE.sha256)
export PYTHONPATH="$stage:$prior:$work:$model:$model/runtime:$model/repo"

python -B fixture_even_route.py
seeds=(731201 731211 731221)
index=${SLURM_ARRAY_TASK_ID:?Missing array index}
[[ $index =~ ^[0-2]$ ]]
seed=${seeds[index]}
exec python -B run_even_route.py --root "$model" --work "$work" --stage "$stage" \
    --archive "$prior/outcomes.json.gz" --even-reference "$prior/even-$seed.private.json" --seed "$seed"

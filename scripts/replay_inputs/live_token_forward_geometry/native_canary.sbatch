#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ $# != 1 || -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
    printf 'Usage: %s OWNER_STAGE (one non-array GPU allocation)\n' "$0" >&2
    exit 2
fi
cd -- "$1"
stage=$(pwd -P)
[[ -O . && $(stat -c %a .) == 700 ]]
seal=CANARY.sha256
receipt=forward-geometry-canary-731201.safe.json
[[ ! -e $seal && ! -L $seal && ! -e $receipt && ! -L $receipt ]]
sha256sum -c --quiet SOURCE.sha256

module load pytorch/2.8.0
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
base=/blue/bala1s/$USER
work=$base/kam_live_token_factorial_nov28_v1
model=$base/kam_llama3_factorial_v1
prior=/blue/uf-dsi/$USER/kam_live_token_even_development_v2
(cd "$prior" && sha256sum -c --quiet SOURCE.sha256)
(cd "$work" && sha256sum -c --quiet "$prior/EVALUATOR.sha256")
export PYTHONPATH="$stage:$prior:$work:$model:$model/runtime:$model/repo"

python -B fixture_native_scores.py
python -B run_native_canary.py --root "$model" --work "$work" --stage "$stage" --archive "$prior/outcomes.json.gz"
temporary=$(mktemp .forward-geometry-canary.XXXXXX)
trap 'rm -f -- "$temporary"' EXIT
sha256sum "$receipt" SOURCE.sha256 > "$temporary"
ln -- "$temporary" "$seal"

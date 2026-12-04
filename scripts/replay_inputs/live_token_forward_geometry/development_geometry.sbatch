#!/usr/bin/env bash
set -euo pipefail
umask 077
if [[ $# != 2 || ! ${2:-} =~ ^[0-9a-f]{64}$ ]]; then
    printf 'Usage: %s STAGE EXPECTED_SOURCE_MANIFEST_SHA\n' "$0" >&2
    exit 2
fi
cd -- "$1"
stage=$(pwd -P)
[[ -O . && $(stat -c %a .) == 700 ]]
printf '%s  %s\n' "$2" SOURCE.sha256 | sha256sum -c --quiet
sha256sum -c --quiet SOURCE.sha256

runtime=/blue/uf-dsi/$USER
parity=$runtime/kam_hotpot_forward_native_canary_v1
prior=$runtime/kam_live_token_even_development_v2
base=/blue/bala1s/$USER
work=$base/kam_live_token_factorial_nov28_v1
model=$base/kam_llama3_factorial_v1
receipt=forward-geometry-canary-731201.safe.json
(
    cd "$parity"
    printf '%s  %s\n' 799276d823f6f7997a6c21d2e59ae9ce3a751292ddadc98e493cd68946e9a0ef CANARY.sha256 | sha256sum -c --quiet
    sha256sum -c --quiet CANARY.sha256 SOURCE.sha256
    cmp -s native_scores.py "$stage/native_scores.py"
    cmp -s run_native_canary.py "$stage/run_native_canary.py"
)
(cd "$prior" && sha256sum -c --quiet SOURCE.sha256)
(cd "$work" && sha256sum -c --quiet "$prior/EVALUATOR.sha256")
module load pytorch/2.8.0
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$stage:$prior:$work:$model:$model/runtime:$model/repo"
seeds=(731201 731211 731221)
index=${SLURM_ARRAY_TASK_ID:?Expected one task per paired fit}
[[ $index =~ ^[0-2]$ ]]
python -B fixture_native_scores.py
exec python -B run_development_geometry.py --root "$model" --work "$work" --stage "$stage" \
    --archive "$prior/outcomes.json.gz" --canary "$parity/$receipt" --seed "${seeds[index]}"

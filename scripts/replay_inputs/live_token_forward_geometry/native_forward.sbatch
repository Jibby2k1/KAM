#!/usr/bin/env bash
set -euo pipefail
umask 077
unset PYTHONOPTIMIZE PYTHONHOME

if [[ $# != 4 || ! $2 =~ ^[0-9a-f]{64}$ || ! $3 =~ ^[0-9a-f]{64}$ || ! $4 =~ ^[0-9a-f]{64}$ ]]; then
    printf 'Usage: %s SCORE_STAGE SOURCE_MANIFEST_SHA NATIVE_PROTOCOL_SHA BLIND_WIRE_SHA\n' "$0" >&2
    exit 2
fi
cd -- "$1"
stage=$(pwd -P)
[[ -O . && -O worker && ! -L worker ]]
(( (8#$(stat -c %a .) & 0777) == 0700 && (8#$(stat -c %a worker) & 0777) == 0700 ))
[[ -f worker/wire.private.json && ! -L worker/wire.private.json && -O worker/wire.private.json ]]
(( (8#$(stat -c %a worker/wire.private.json) & 0777) == 0600 ))
[[ ! -e owner && ! -L owner ]]

source_sha=$2
native_sha=$3
wire_sha=$4
[[ $native_sha == e8a27c0e42093d696dfeedd7d97d673d6115fa0ede1ce7db1e1413176cfbfa57 ]]
pin() {
    printf '%s  %s\n' "$1" "$2" | sha256sum --strict --quiet -c
}
pin "$source_sha" SOURCE.sha256
sha256sum --strict --quiet -c SOURCE.sha256
pin 9b7411f2fddfd5b0af893684d74a67eae67813e5388c434aae33f30f2aac1246 ARCHIVED_NATIVE.sha256
sha256sum --strict --quiet -c ARCHIVED_NATIVE.sha256
pin 65d0e18b928081afdbdc5f3f5a012a7cf72d4d95d08b002488d28ab047a6d6db TWOWIKI_SOURCE_PROTOCOL.md
pin 76eb50ec676731e7aac79023e503abf76d4f1d795dfea2fc3dc79f3607921541 TWOWIKI_RENDER_PROTOCOL.md
pin e585d8c98b7ad40879d6a4f84dbb493bdc9c8188d7b9d5ba0f950eb148dac9bf TWOWIKI_PRECISION_PROTOCOL.md
pin "$native_sha" TWOWIKI_NATIVE_PROTOCOL.md
pin "$wire_sha" worker/wire.private.json
pin e4b03102282f43262267085eb3c488391370216b5565f981545dbe6d9a6d6477 fit-authority.json

runtime="/blue/uf-dsi/$USER"
base="/blue/bala1s/$USER"
work="$base/kam_live_token_factorial_nov28_v1"
model="$base/kam_llama3_factorial_v1"
original_manifest="$runtime/kam_hotpot_weight_observation_v1/EVALUATOR.sha256"
pin a69a38ee8a28c7df25ce3278573da085a13f1397a0979054b82d82aa511821b2 "$original_manifest"
(cd "$work" && sha256sum --strict --quiet -c "$original_manifest")
cmp -s "$work/kam_live_token_factorial.py" "$stage/archived-native/scripts/kam_live_token_factorial.py"

module load pytorch/2.8.0
source "$runtime/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONNOUSERSITE=1 PYTHONPYCACHEPREFIX="$stage/.disabled-pycache"
[[ ! -e $PYTHONPYCACHEPREFIX && ! -L $PYTHONPYCACHEPREFIX ]]
export PYTHONPATH="$stage:$stage/archived-native/scripts:$stage/archived-native"
case "$SLURM_ARRAY_TASK_ID" in
    0) seed=731201 ;;
    1) seed=731211 ;;
    2) seed=731221 ;;
    *) printf 'Unexpected native fit index\n' >&2; exit 2 ;;
esac

python -B fixture_native_forward.py
python -B fixture_native_scores.py
python -B - <<'PYTHON'
from pathlib import Path

from run_native_forward import approved_imports

approved_imports(Path.cwd())
from eval_kam_pretrained import next_logits, pad
from run_fit_probe import admit_weights, verify_registered_model
assert all(callable(helper) for helper in (next_logits, pad, admit_weights, verify_registered_model))
PYTHON
exec python -B run_native_forward.py \
    --root "$model" --work "$work" --stage "$stage" --fit-authority "$stage/fit-authority.json" \
    --wire "$stage/worker/wire.private.json" --wire-sha256 "$wire_sha" \
    --protocol "$stage/TWOWIKI_NATIVE_PROTOCOL.md" --protocol-sha256 "$native_sha" \
    --source-manifest-sha256 "$source_sha" --seed "$seed"

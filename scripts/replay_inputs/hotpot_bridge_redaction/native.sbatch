#!/usr/bin/env bash
set -euo pipefail
umask 077
unset PYTHONPATH PYTHONOPTIMIZE PYTHONHOME

[[ $# == 3 ]]
for digest in "$@"; do [[ "$digest" =~ ^[a-f0-9]{64}$ ]]; done
manifest_pin=$1
protocol_pin=$2
wire_pin=$3
base="/blue/uf-dsi/$USER"
stage="${SLURM_SUBMIT_DIR:?}"
runtime="$base/kam_twowiki_native_score_v1"
work="/blue/bala1s/$USER/kam_live_token_factorial_nov28_v1"
model="/blue/bala1s/$USER/kam_llama3_factorial_v1"
[[ "$stage" == "$base"/kam_hotpot_bridge_redaction_v1.* ]]
[[ "${SLURM_ARRAY_TASK_COUNT:?}" == 3 && "${SLURM_ARRAY_TASK_MIN:?}" == 0 && "${SLURM_ARRAY_TASK_MAX:?}" == 2 ]]
[[ "${SLURM_JOB_PARTITION:?}" == hpg-rtx6000 ]]
case "${SLURM_JOB_ACCOUNT:?}" in
    joel.harley|uf-dsi) ;;
    *) exit 2 ;;
esac
case "${SLURM_ARRAY_TASK_ID:?}" in
    0) seed=731201 ;;
    1) seed=731211 ;;
    2) seed=731221 ;;
    *) exit 2 ;;
esac
for directory in "$stage" "$stage/worker" "$stage/results" "$stage/logs"; do
    [[ -d "$directory" && -O "$directory" && ! -L "$directory" && "$(stat -c %a "$directory")" == 700 ]]
done
[[ ! -e "$stage/owner" && ! -L "$stage/owner" ]]
wire="$stage/worker/wire.private.json"
[[ -f "$wire" && -O "$wire" && ! -L "$wire" && "$(stat -c %a "$wire")" == 600 ]]

pin() { printf '%s  %s\n' "$1" "$2" | sha256sum --strict --quiet -c; }
cd -- "$stage"
[[ "$(pwd -P)" == "$stage" ]]
pin "$manifest_pin" SOURCE.sha256
sha256sum --strict --quiet -c SOURCE.sha256
pin "$protocol_pin" PROTOCOL.md
pin "$wire_pin" "$wire"
(
    cd -- "$runtime"
    pin f2a78bfa05c1d985b378c100a0a915ee033eb40dde42f71b8988c4d40397b16d SOURCE.sha256
    sha256sum --strict --quiet -c SOURCE.sha256
    pin 9b7411f2fddfd5b0af893684d74a67eae67813e5388c434aae33f30f2aac1246 ARCHIVED_NATIVE.sha256
    sha256sum --strict --quiet -c ARCHIVED_NATIVE.sha256
    pin e4b03102282f43262267085eb3c488391370216b5565f981545dbe6d9a6d6477 fit-authority.json
)
original_manifest="$base/kam_hotpot_weight_observation_v1/EVALUATOR.sha256"
pin a69a38ee8a28c7df25ce3278573da085a13f1397a0979054b82d82aa511821b2 "$original_manifest"
(cd "$work" && sha256sum --strict --quiet -c "$original_manifest")
cmp -s "$work/kam_live_token_factorial.py" "$runtime/archived-native/scripts/kam_live_token_factorial.py"

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONNOUSERSITE=1 PYTHONPYCACHEPREFIX="$stage/.disabled-pycache"
[[ ! -e $PYTHONPYCACHEPREFIX && ! -L $PYTHONPYCACHEPREFIX ]]
export PYTHONPATH="$runtime:$runtime/archived-native/scripts:$runtime/archived-native"
exec python -BWerror worker.py --root "$model" --work "$work" --stage "$stage" --runtime "$runtime" \
    --fit-authority "$runtime/fit-authority.json" --wire "$wire" --wire-sha256 "$wire_pin" \
    --protocol-sha256 "$protocol_pin" --stage-sha256 "$manifest_pin" --seed "$seed"

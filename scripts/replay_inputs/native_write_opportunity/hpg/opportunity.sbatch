#!/usr/bin/env bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE

usage() {
    printf 'Usage: %s SOURCE_MANIFEST_SHA PROTOCOL_SHA WIRE_SHA canary|fit [CANARY_SHA]\n' "$0" >&2
    exit 2
}

if [[ $# -lt 4 || $# -gt 5 || ! $1 =~ ^[0-9a-f]{64}$ || ! $2 =~ ^[0-9a-f]{64}$ || ! $3 =~ ^[0-9a-f]{64}$ ]]; then
    usage
fi
source_sha=$1
protocol_sha=$2
wire_sha=$3
phase=$4
case "$phase" in
    canary)
        [[ $# == 4 && -z ${SLURM_ARRAY_TASK_ID-} ]] || usage
        seed=731201
        mode=(--canary)
        ;;
    fit)
        [[ $# == 5 && $5 =~ ^[0-9a-f]{64}$ ]] || usage
        case "${SLURM_ARRAY_TASK_ID-}" in
            0) seed=731201 ;;
            1) seed=731211 ;;
            2) seed=731221 ;;
            *) usage ;;
        esac
        mode=(--canary-sha256 "$5")
        ;;
    *) usage ;;
esac
[[ ${SLURM_JOB_ID-} =~ ^[1-9][0-9]*$ ]]

runtime="/blue/uf-dsi/$USER"
stage="$runtime/kam_twowiki_native_write_opportunity_v1"
base="/blue/bala1s/$USER"
model="$base/kam_llama3_factorial_v1"
work="$base/kam_live_token_factorial_nov28_v1"
original_manifest="$runtime/kam_hotpot_weight_observation_v1/EVALUATOR.sha256"
[[ -d $stage && ! -L $stage && -O $stage ]]
cd -- "$stage"
stage=$(pwd -P)
[[ $(stat -c %a .) == 700 ]]
[[ -d capsule && ! -L capsule && -O capsule && $(stat -c %a capsule) == 700 ]]
wire="$stage/capsule/opportunity-wire.private.json"
[[ -f $wire && ! -L $wire && -O $wire && $(stat -c %a -- "$wire") == 600 ]]

pin() {
    printf '%s  %s\n' "$1" "$2" | sha256sum --strict --quiet -c
}

pin "$source_sha" SOURCE.sha256
sha256sum --strict --quiet -c SOURCE.sha256
pin "$protocol_sha" PROTOCOL.md
pin "$wire_sha" "$wire"
if [[ $phase == fit ]]; then
    pin "$5" opportunity-canary-731201.safe.json
fi
pin 9b7411f2fddfd5b0af893684d74a67eae67813e5388c434aae33f30f2aac1246 ARCHIVED_NATIVE.sha256
sha256sum --strict --quiet -c ARCHIVED_NATIVE.sha256
pin e4b03102282f43262267085eb3c488391370216b5565f981545dbe6d9a6d6477 fit-authority.json
pin a69a38ee8a28c7df25ce3278573da085a13f1397a0979054b82d82aa511821b2 "$original_manifest"
(cd "$work" && sha256sum --strict --quiet -c "$original_manifest")
cmp -s "$work/kam_live_token_factorial.py" "$stage/archived-native/scripts/kam_live_token_factorial.py"

module load pytorch/2.8.0
source "$runtime/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 PYTHONPATH="$stage:$stage/archived-native/scripts:$stage/archived-native"
export PYTHONPYCACHEPREFIX="$stage/.disabled-pycache"
[[ ! -e $PYTHONPYCACHEPREFIX && ! -L $PYTHONPYCACHEPREFIX ]]

if [[ $phase == canary ]]; then
    python -B fixture_opportunity.py
fi

exec python -B run_opportunity.py \
    --stage "$stage" --root "$model" --work "$work" \
    --wire "$wire" --wire-sha256 "$wire_sha" \
    --protocol "$stage/PROTOCOL.md" --protocol-sha256 "$protocol_sha" \
    --source-manifest-sha256 "$source_sha" --fit-authority "$stage/fit-authority.json" \
    --seed "$seed" "${mode[@]}"

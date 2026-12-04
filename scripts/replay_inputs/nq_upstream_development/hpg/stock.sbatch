#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE
stage=$SLURM_SUBMIT_DIR
phase=${1:?}
source_sha=${2:?}
protocol_sha=${3:?}
wire_sha=${4:?}
canary_sha=${5:-}
for pin in "$source_sha" "$protocol_sha" "$wire_sha"; do [[ "$pin" =~ ^[a-f0-9]{64}$ ]]; done
case "${SLURM_ARRAY_TASK_ID-}" in
  0) seed=731201 ;;
  1) seed=731211 ;;
  2) seed=731221 ;;
  *) exit 64 ;;
esac
base=/blue/uf-dsi/$USER
prior=/blue/bala1s/$USER
work=$prior/kam_live_token_factorial_nov28_v1
model=$prior/kam_llama3_factorial_v1
wire=$base/kam_nq_upstream_issuer_v1/capsule/development-capsule.private.json
original_manifest=$base/kam_hotpot_weight_observation_v1/EVALUATOR.sha256
cd "$stage"
[[ -O . && $(stat -c %a .) == 700 && -O "$wire" && $(stat -c %a "$wire") == 600 ]]
printf '%s  %s\n' "$source_sha" SOURCE.sha256 "$protocol_sha" PROTOCOL.md "$wire_sha" "$wire" \
  9b7411f2fddfd5b0af893684d74a67eae67813e5388c434aae33f30f2aac1246 ARCHIVED_NATIVE.sha256 \
  e4b03102282f43262267085eb3c488391370216b5565f981545dbe6d9a6d6477 fit-authority.json \
  a69a38ee8a28c7df25ce3278573da085a13f1397a0979054b82d82aa511821b2 "$original_manifest" | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
sha256sum --strict --quiet -c ARCHIVED_NATIVE.sha256
(cd "$work" && sha256sum --strict --quiet -c "$original_manifest")
cmp -s "$work/kam_live_token_factorial.py" "$stage/archived-native/scripts/kam_live_token_factorial.py"
module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$stage:$stage/archived-native/scripts:$stage/archived-native"
extra=()
case "$phase" in
  canary)
    [[ -z "$canary_sha" ]]
    python -B -W error "$stage/fixture_up_exchange.py"
    python -B -W error "$stage/fixture_upstream_stock.py"
    ;;
  stock)
    [[ "$canary_sha" =~ ^[a-f0-9]{64}$ ]]
    extra=(--canary-sha256 "$canary_sha")
    ;;
  *) exit 64 ;;
esac
exec python -B "$stage/run_upstream_stock.py" --phase "$phase" --seed "$seed" \
  --stage "$stage" --work "$work" --root "$model" --wire "$wire" --wire-sha256 "$wire_sha" \
  --protocol "$stage/PROTOCOL.md" --protocol-sha256 "$protocol_sha" --source-manifest-sha256 "$source_sha" \
  --fit-authority "$stage/fit-authority.json" "${extra[@]}"

#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE
stage=$SLURM_SUBMIT_DIR
source_sha=${1:?}
[[ "$source_sha" =~ ^[a-f0-9]{64}$ ]]
base=/blue/uf-dsi/$USER
archive=/blue/bala1s/$USER
wire=$base/kam_nq_upstream_issuer_v1/capsule/development-capsule.private.json
fit=$archive/kam_live_token_factorial_nov28_v1
model=$archive/kam_llama3_factorial_v1
protocol=1c14bd319409b4bd03caea96955010d507a903543170bf848b4c7d66131808b4
reference=f8212dfae088a8565da8f05a33e0fa1423fd9f655b8f3b1c40ac329daf85579c
wire_sha=76895dec1cd98dadeec684a3e7f9fdcf275d596ce3bcffcfff22b9cb971c964d
cd "$stage"
printf '%s  %s\n' "$source_sha" SOURCE.sha256 "$protocol" PROTOCOL.md "$reference" REFERENCE_PROTOCOL.md "$wire_sha" "$wire" \
  9b7411f2fddfd5b0af893684d74a67eae67813e5388c434aae33f30f2aac1246 ARCHIVED_NATIVE.sha256 \
  e4b03102282f43262267085eb3c488391370216b5565f981545dbe6d9a6d6477 fit-authority.json | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
sha256sum --strict --quiet -c ARCHIVED_NATIVE.sha256
module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$stage:$stage/archived-native/scripts:$stage/archived-native"
python -B -W error "$stage/fixture_base_reference.py"
result="$stage/base-reference.safe.json"
python -B "$stage/run_base_reference.py" --stage "$stage" --root "$model" --work "$fit" \
  --fit-authority "$stage/fit-authority.json" --wire "$wire" --wire-sha256 "$wire_sha" \
  --protocol "$stage/PROTOCOL.md" --protocol-sha256 "$protocol" --source-manifest-sha256 "$source_sha" \
  --reference-prospect "$stage/REFERENCE_PROTOCOL.md" --reference-prospect-sha256 "$reference" --out "$result"
sha256sum "$result"

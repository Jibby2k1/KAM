#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
wire_sha=$2
cd "$stage"
[[ $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256
test ! -e owner && test ! -e custody && test ! -L owner && test ! -L custody

model_root=/blue/bala1s/$USER/kam_llama3_factorial_v1
model_pin=d05cf9e23791cef700188ca67c41c889cb94c69c038b00af1c8fe21de5b505ab
protocol_pin=f20f8a9d7ac1a19a7f34597f1ac85437fe350147485a2b4f737805d3732c0048
printf '%s  %s\n' "$model_pin" "$model_root/model-sha256.txt" | sha256sum -c --quiet
(cd "$model_root/model" && sha256sum -c --quiet "$model_root/model-sha256.txt")
module load pytorch/2.8.0
source "/blue/uf-dsi/$USER/venvs/kam/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

exec python -B run_canary.py --wire wire.private.json --wire-sha256 "$wire_sha" \
  --protocol PROSPECT.md --protocol-sha256 "$protocol_pin" --model-root "$model_root" \
  --output canary-raw-scores.private.json

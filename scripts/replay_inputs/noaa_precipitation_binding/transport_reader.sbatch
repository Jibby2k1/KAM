#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
wire_sha=$2
cd "$stage"
sha256sum -c --quiet SOURCE.sha256
test ! -e owner && test ! -e custody && test ! -L owner && test ! -L custody
model_root="/blue/bala1s/$USER/kam_llama3_factorial_v1"
printf '%s  %s\n' d05cf9e23791cef700188ca67c41c889cb94c69c038b00af1c8fe21de5b505ab "$model_root/model-sha256.txt" | sha256sum -c --quiet
(cd "$model_root/model" && sha256sum -c --quiet "$model_root/model-sha256.txt")
module load pytorch/2.8.0
source "/blue/uf-dsi/$USER/venvs/kam/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
exec python -B run_transport_reader.py --wire "$stage/transport-token-tape.private.json" \
  --wire-sha256 "$wire_sha" --protocol "$stage/READER_TRANSPORT_PROSPECT.md" --model-root "$model_root" \
  --output "$stage/noaa-reader-transport-raw-scores.private.json"

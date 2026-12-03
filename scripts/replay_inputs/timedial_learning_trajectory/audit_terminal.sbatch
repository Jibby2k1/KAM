#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
cd "$stage"
[[ $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256
module load pytorch/2.8.0
source "/blue/uf-dsi/$USER/venvs/kam/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python -B audit_terminal.py \
    --original "/blue/bala1s/$USER/kam_llama3_factorial_v1" \
    --trajectory "/blue/bala1s/$USER/kam_llama_learning_dynamics_nov30_v1" \
    --archive ld-llama-trajectories-outcomes.json.gz --qualification qualification-v1.safe.json \
    --out terminal-audit.safe.json

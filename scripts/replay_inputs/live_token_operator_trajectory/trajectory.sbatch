#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
cd "$stage"
[[ $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256
module load pytorch/2.8.0
source "/blue/uf-dsi/$USER/venvs/kam/bin/activate"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python -B trajectory.py --self-test
exec python -B trajectory.py --work "/blue/bala1s/$USER/kam_live_token_factorial_nov28_v1" \
    --archive outcomes.json.gz --out trajectory.safe.json --threads 2

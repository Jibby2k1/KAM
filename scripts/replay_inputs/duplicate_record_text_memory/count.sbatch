#!/usr/bin/env bash
set -euo pipefail
umask 077
stage="${1:?}"
cd "$stage"
sha256sum --quiet -c COUNT.sha256
root="/blue/uf-dsi/$USER"
tape="$root/kam_wiki_recurrent_tape_v1.xAhvm0Gn/tape-private"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
module load pytorch/2.8.0
seeds=(881431 881449 881461)
i="${SLURM_ARRAY_TASK_ID:?}"
seed="${seeds[i]}"
python -B count_reference.py fit "$tape" held-private /dev/null "count-$seed-fit.safe.json" --seed "$seed"
exec python -B count_reference.py held "$tape" held-private "count-$seed-fit.safe.json" "count-$seed-held.safe.json" --seed "$seed"

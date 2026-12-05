#!/usr/bin/env bash
set -euo pipefail
umask 077
stage="${1:?}"
phase="${2:?}"
cd "$stage"
sha256sum --quiet -c SOURCE.sha256
root="/blue/uf-dsi/$USER"
prior="$root/kam_wiki_aux_fit_v1.sGQxnoLC"
export PYTHONPATH="$prior"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
tape="$root/kam_wiki_recurrent_tape_v1.xAhvm0Gn/tape-private"
module load pytorch/2.8.0
if [[ "$phase" == panel ]]; then
    python -B pg19_panel.py raw "$tape" "$stage/held-private"
    exec python -B memory_fit.py fixture --device cpu --output fixture-cpu.safe.json
fi
if [[ "$phase" == fixture ]]; then
    exec python -B memory_fit.py fixture --output fixture-cuda.safe.json
fi
if [[ "$phase" == seal ]]; then
    exec python -B memory_fit.py seal --tape "$tape" --panel "$stage/held-private" --root "$stage/weights" --output seal.safe.json
fi
seeds=(881431 881449 881461)
arms=(ordinary flat grouped)
task="${SLURM_ARRAY_TASK_ID:?}"
seed="${seeds[task%3]}"
arm="${arms[task/3]}"
if [[ "$phase" == fit ]]; then
    exec python -B memory_fit.py fit --tape "$tape" --root "$stage/weights" --seed "$seed" --arm "$arm"
fi
if [[ "$phase" == held ]]; then
    exec python -B memory_fit.py held --tape "$tape" --panel "$stage/held-private" --root "$stage/weights" --seal "$stage/seal.safe.json" --seed "$seed" --arm "$arm" --output "$stage/results/$arm-$seed.safe.json"
fi
exit 2

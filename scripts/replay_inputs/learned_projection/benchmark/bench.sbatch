#!/usr/bin/env bash
set -euo pipefail
umask 077
prior=${1:?}
previous=${2:?}
cd "${3:?}"
sha256sum --quiet -c BENCH.sha256
export PYTHONPATH="$PWD:$prior:$previous"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1
python=/blue/uf-dsi/rvalle1/venvs/kam/bin/python
case "${4:?}" in
  prep) exec "$python" -B benchmark/prepare_matched.py /blue/uf-dsi/rvalle1/kam_subword_utility_dec06_v1/bench/source "$prior" benchmark ;;
  score) exec "$python" -B benchmark/evaluate.py "$prior" "$previous" . benchmark ;;
  *) exit 2 ;;
esac

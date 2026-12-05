#!/usr/bin/env bash
set -euo pipefail
umask 077
stage="${1:?}"
role="${2:?}"
cd "$stage"
sha256sum --quiet -c SOURCE.sha256
sha256sum --quiet -c INPUTS.sha256
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
tape=/blue/uf-dsi/rvalle1/kam_wiki_recurrent_tape_v1.xAhvm0Gn/tape-private
aux=/blue/uf-dsi/rvalle1/kam_wiki_cue_objective_v1.ztIwYLLR/cues-private
fresh=/blue/uf-dsi/rvalle1/kam_wiki_aux_held_v1.hi1MxdDV/held-private
historical=/blue/uf-dsi/rvalle1/kam_wiki_recurrent_fit_v1.6nCFX63V/cues-private
seeds=(881431 881449 881461)
fronts=(local6 recurrent)
modes=(ordinary intact erased)
i="${SLURM_ARRAY_TASK_ID:?}"
if [[ "$role" == fixture_cuda ]]; then
  tmp="$stage/fixture-$i"
  mkdir "$tmp"
  exec python -B fit_aux.py fixture_cuda "$tmp/tape" "$tmp/aux" "$tmp/fresh" "$tmp/historical" "$tmp/rows" "${seeds[0]}" "${fronts[i%2]}" "${modes[i]}"
fi
exec python -B fit_aux.py "$role" "$tape" "$aux" "$fresh" "$historical" "$stage/rows" "${seeds[i/6]}" "${fronts[i%2]}" "${modes[i/2%3]}"

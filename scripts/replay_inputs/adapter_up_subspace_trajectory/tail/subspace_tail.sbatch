#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
[[ $# == 1 && "$1" =~ ^[a-f0-9]{64}$ && "${SLURM_JOB_PARTITION:?}" == hpg-default && -z "${SLURM_JOB_GPUS:-}" ]]
stage=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
parent=$base/kam_adapter_up_subspace_v1
fit=$base/kam_nq_upstream_native_v1
work=/blue/bala1s/$USER/kam_live_token_factorial_nov28_v1
safe=$base/kam_adapter_up_subspace_results_v1/up-subspace-54243071.safe.json
results=$base/kam_adapter_up_subspace_tail_results_v1
cd "$stage"
printf '%s  %s\n' "$1" SOURCE.sha256 \
  2ee71bc1a3d2ec9c17eb81f7c9beebc79121390f5a5d63b40f26832362061958 "$safe" \
  e4b03102282f43262267085eb3c488391370216b5565f981545dbe6d9a6d6477 "$fit/fit-authority.json" \
  2e63e022576cdac2f1cff38f91f203c4f2b051784bc4769ed555fdef859f6131 "$fit/fit_probe_layout.py" | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
(
  cd "$parent"
  printf '%s  %s\n' bd19ea2f5e6ffcc2cc61a209b4aae528d70286c66e5c2d6cefefae99c836bda9 SOURCE.sha256 | sha256sum --strict --quiet -c
  sha256sum --strict --quiet -c SOURCE.sha256
)
module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONPATH="$stage:$parent:$fit"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -W error fixture_audit_subspace_tail.py >&2
exec python -B -W error audit_subspace_tail.py --receipt "$safe" \
  --work "$work" --fit-authority "$fit/fit-authority.json" \
  --protocol "$parent/PROTOCOL.md" --out "$results/up-subspace-tail-$SLURM_JOB_ID.safe.json"

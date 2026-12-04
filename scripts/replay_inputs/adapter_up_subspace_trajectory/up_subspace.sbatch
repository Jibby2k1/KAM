#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH

[[ $# == 1 && "$1" =~ ^[a-f0-9]{64}$ && "${SLURM_JOB_PARTITION:?}" == hpg-default && -z "${SLURM_JOB_GPUS:-}" ]]
stage=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
fit=$base/kam_nq_upstream_native_v1
work=/blue/bala1s/$USER/kam_live_token_factorial_nov28_v1
out=$base/kam_adapter_up_subspace_results_v1
protocol=3a202bcd7fbba0f70dc3db4db81e31e08ef81e80a86d068729f270614d6fb764
cd "$stage"
printf '%s  %s\n' "$1" SOURCE.sha256 "$protocol" PROTOCOL.md \
  e4b03102282f43262267085eb3c488391370216b5565f981545dbe6d9a6d6477 "$fit/fit-authority.json" \
  2e63e022576cdac2f1cff38f91f203c4f2b051784bc4769ed555fdef859f6131 "$fit/fit_probe_layout.py" | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONPATH="$stage:$fit"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B -W error fixture_up_subspace_trajectory.py >&2
exec python -B -W error up_subspace_trajectory.py --work "$work" --fit-authority "$fit/fit-authority.json" \
  --protocol PROTOCOL.md --protocol-sha256 "$protocol" --out "$out/up-subspace-$SLURM_JOB_ID.safe.json"

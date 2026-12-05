#!/usr/bin/env bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE

[[ $# == 2 && $2 =~ ^[0-9a-f]{64}$ && -n ${SLURM_JOB_ID:-} ]]
cd -- "$1"
[[ -O . && -f SOURCE.sha256 && ! -L SOURCE.sha256 ]]
(( (8#$(stat -c %a .) & 0777) == 0700 ))
printf '%s  %s\n' "$2" SOURCE.sha256 | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256

runtime="/blue/uf-dsi/$USER"
owner="$runtime/kam_twowiki_native_owner_grade_v1"
printf '%s  %s\n' 21e7754d034e523673bbe5316fc129245fa2077f0f8476f8494cb1f133d70903 \
  "$owner/owner_admission.py" | sha256sum --strict --quiet -c
printf '%s  %s\n' 70b68f0eaa5ea20df3fb9c67154b4a080a1963a9f3c70ad855d8298d937507e9 \
  "$owner/native_contract.py" | sha256sum --strict --quiet -c
printf '%s  %s\n' 6739571cb99b19133ea72e4ef51e08bd50677669e46e30e3187dfee730e7968f \
  "$owner/reduce_native_forward.py" | sha256sum --strict --quiet -c
module load pytorch/2.8.0
source "$runtime/venvs/kam/bin/activate"
export PYTHONPATH="$owner" PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -m 700 "result-$SLURM_JOB_ID"
exec python -B geometry.py --owner "$owner" --scored "$runtime/kam_twowiki_native_score_v1" \
    --panels "$runtime/kam_twowiki_native_panel_seal_v1" \
    --original "$owner/native-forward.safe.json" \
    --original-sha ae45847fd24f12c396390204a1c257378770b1afe4c8f3425d5dd1f064626229 \
    --execution "$owner/owner-execution.safe.json" \
    --execution-sha d80ee33e6a0a42edec43393f809130f274a442b4f28b044b91016e332a62228d \
    --out "result-$SLURM_JOB_ID/head-geometry.safe.json"

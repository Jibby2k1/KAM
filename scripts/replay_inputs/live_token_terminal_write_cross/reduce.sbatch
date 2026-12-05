#!/usr/bin/env bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE
[[ $# == 6 && $2 =~ ^[0-9a-f]{64}$ && $4 =~ ^[0-9a-f]{64}$ && $5 =~ ^[0-9]+$ && $6 =~ ^[0-9]+$ ]]
cd -- "$1"
owner=$(pwd -P)
[[ -O . && -f SOURCE.sha256 && ! -L SOURCE.sha256 ]]
(( (8#$(stat -c %a .) & 0777) == 0700 ))
runtime="/blue/uf-dsi/$USER"
previous="$runtime/kam_twowiki_native_owner_grade_v1"
reference="$runtime/kam_twowiki_native_score_v1"
prior="$runtime/kam_twowiki_native_write_geometry_v1.ndfenpNB"
pin() { printf '%s  %s\n' "$1" "$2" | sha256sum --strict --quiet -c; }
pin "$2" SOURCE.sha256
sha256sum --strict --quiet -c SOURCE.sha256
pin 21e7754d034e523673bbe5316fc129245fa2077f0f8476f8494cb1f133d70903 "$previous/owner_admission.py"
pin 70b68f0eaa5ea20df3fb9c67154b4a080a1963a9f3c70ad855d8298d937507e9 "$previous/native_contract.py"
pin 6739571cb99b19133ea72e4ef51e08bd50677669e46e30e3187dfee730e7968f "$previous/reduce_native_forward.py"
pin "$4" "$3/SOURCE.sha256"
(cd "$3" && sha256sum --strict --quiet -c SOURCE.sha256)
module load pytorch/2.8.0
source "$runtime/venvs/kam/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONPATH="$owner:$previous"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -m 700 "result-$SLURM_JOB_ID"
exec python -B reduce.py --cross "$3" --cross-sha "$4" --scored "$reference" \
    --scored-execution "$previous/owner-execution.safe.json" --prior "$prior" \
    --panels "$runtime/kam_twowiki_native_panel_seal_v1" --out "result-$SLURM_JOB_ID/terminal-cross.safe.json" \
    --worker "${5}_0" uf-dsi --worker "${5}_1" uf-dsi --worker "${6}_2" joel.harley

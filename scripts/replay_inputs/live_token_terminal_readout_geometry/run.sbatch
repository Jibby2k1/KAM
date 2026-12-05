#!/usr/bin/env bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE
[[ $# == 2 && $2 =~ ^[0-9a-f]{64}$ ]]
cd -- "$1"
owner=$(pwd -P)
[[ -O . && -f SOURCE.sha256 && ! -L SOURCE.sha256 ]]
(( (8#$(stat -c %a .) & 0777) == 0700 ))
runtime="/blue/uf-dsi/$USER"
original="$runtime/kam_twowiki_native_owner_grade_v1"
capture="$runtime/kam_twowiki_native_write_geometry_v1.ndfenpNB"
cross="$runtime/kam_twowiki_native_terminal_cross_v1.GIO40Mhq"
pin() { printf '%s  %s\n' "$1" "$2" | sha256sum --strict --quiet -c; }
pin "$2" SOURCE.sha256
sha256sum --strict --quiet -c SOURCE.sha256
pin 21e7754d034e523673bbe5316fc129245fa2077f0f8476f8494cb1f133d70903 "$original/owner_admission.py"
pin 70b68f0eaa5ea20df3fb9c67154b4a080a1963a9f3c70ad855d8298d937507e9 "$original/native_contract.py"
pin 6739571cb99b19133ea72e4ef51e08bd50677669e46e30e3187dfee730e7968f "$original/reduce_native_forward.py"
module load pytorch/2.8.0
source "$runtime/venvs/kam/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONPATH="$owner:$original"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -m 700 "result-$SLURM_JOB_ID"
exec python -B readout.py --out "result-$SLURM_JOB_ID/readout-geometry.safe.json" \
    --model "/blue/bala1s/$USER/kam_llama3_factorial_v1" --capture "$capture" --cross "$cross" \
    --scored "$runtime/kam_twowiki_native_score_v1" --scored-execution "$original/owner-execution.safe.json" \
    --panels "$runtime/kam_twowiki_native_panel_seal_v1" \
    --write-reducer "$runtime/kam_twowiki_native_write_owner_v2.kfWRot9M/reduce.py" \
    --cross-reducer "$runtime/kam_twowiki_terminal_cross_owner_v1.WZpLVJmy/reduce.py"

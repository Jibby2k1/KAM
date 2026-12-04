#!/usr/bin/env bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE

if [[ $# != 8 || ! $2 =~ ^[0-9a-f]{64}$ ]]; then
    printf 'Usage: %s OWNER_STAGE OWNER_MANIFEST_SHA RAW_731201 SAFE_SHA_731201 RAW_731211 SAFE_SHA_731211 RAW_731221 SAFE_SHA_731221\n' "$0" >&2
    exit 2
fi
[[ -d $1 && ! -L $1 && -O $1 ]]
cd -- "$1"
owner=$(pwd -P)
(( (8#$(stat -c %a .) & 0777) == 0700 ))
[[ -f OWNER.sha256 && ! -L OWNER.sha256 && -O OWNER.sha256 ]]
printf '%s  %s\n' "$2" OWNER.sha256 | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c OWNER.sha256

runtime="/blue/uf-dsi/$USER"
module load pytorch/2.8.0
source "$runtime/venvs/kam/bin/activate"
export PYTHONPATH="$owner" PYTHONNOUSERSITE=1 PYTHONPYCACHEPREFIX="$owner/.disabled-pycache"
[[ ! -e $PYTHONPYCACHEPREFIX && ! -L $PYTHONPYCACHEPREFIX ]]
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B fixture_owner_grade.py
exec python -B owner_admission.py --owner "$owner" \
    --fit 731201 "$3" "$4" --fit 731211 "$5" "$6" --fit 731221 "$7" "$8"

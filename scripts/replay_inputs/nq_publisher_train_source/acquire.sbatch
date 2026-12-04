#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE
[[ $# == 1 && "$1" =~ ^[a-f0-9]{64}$ ]]
stage=$SLURM_SUBMIT_DIR
cd "$stage"
printf '%s  %s\n' "$1" SOURCE.sha256 87c23714f98879fc61d8348ea19693d9be8638b12603ee6141bb7a0508fe9e86 PROTOCOL.md | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
module load pytorch/2.8.0
source "/blue/uf-dsi/$USER/venvs/kam/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
python -B -W error "$stage/fixture_acquire_publisher_train.py"
exec python -B "$stage/acquire_publisher_train.py" --out "$stage/source" --prefix 2 --jobs 2

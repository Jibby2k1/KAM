#!/bin/bash
#SBATCH --job-name=kam-nq-training-geometry
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
is_pin() { [[ "$1" =~ ^[a-f0-9]{64}$ ]]; }
[[ $# == 4 && "${SLURM_JOB_PARTITION:?}" == hpg-default &&
   "${SLURM_JOB_ACCOUNT:?}" == uf-dsi && -z "${SLURM_JOB_GPUS:-}" ]]
is_pin "$1" && is_pin "$2" && [[ "$3" =~ ^[1-9][0-9]*$ ]] && is_pin "$4"
stage="/blue/uf-dsi/$USER/kam_nq_write_native_training_map_geometry_v2"
[[ "$SLURM_SUBMIT_DIR" == "$stage" && -d "$stage" && -O "$stage" &&
   ! -L "$stage" && "$(stat -c '%a' "$stage")" =~ ^2?700$ ]]
cd "$stage"
printf '%s  %s\n' "$1" SOURCE.sha256 "$2" PROTOCOL.md | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
module load pytorch/2.8.0
source "/blue/uf-dsi/$USER/venvs/kam/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python -BWerror fixture_geometry.py >&2
exec python -BWerror measure_trajectory.py --root "$stage" \
  --source-sha256 "$1" --protocol-sha256 "$2" --seal-job "$3" --seal-sha256 "$4"

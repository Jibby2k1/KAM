#!/usr/bin/env bash
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --job-name=kam-e438-geometry
set -euo pipefail
umask 077
if [ "$#" -ne 6 ]; then
  printf '%s\n' 'Expected stage, manifest pin, parent receipt, fit bundle, tuning bundle, output' >&2
  exit 2
fi
stage=$1
stage_pin=$2
parent=$3
fit=$4
tuning=$5
output=$6
cd "$stage"
printf '%s  PHASE_A.sha256\n' "$stage_pin" | sha256sum -c --quiet
sha256sum -c --quiet PHASE_A.sha256
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
exec python -B spectrum_e438.py --parent-selection "$parent" --fit-bundle "$fit" \
  --tuning-bundle "$tuning" --output "$output" --owner-retain-lift

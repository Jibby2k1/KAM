#!/bin/bash
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --job-name=kam-dream-e413-pool-census
set -euo pipefail
umask 077
run=$1
expected=$2
cd "$run/stage-v1"
printf '%s  E413_STAGE.sha256\n' "$expected" | sha256sum -c --quiet
sha256sum -c --quiet E413_STAGE.sha256
module load pytorch/2.8.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
exec python -B census_e413.py --root /blue/uf-dsi/rvalle1 --output "$run/census.safe.json"

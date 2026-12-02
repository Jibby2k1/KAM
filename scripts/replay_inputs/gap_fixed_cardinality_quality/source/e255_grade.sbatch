#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-milan
#SBATCH --job-name=kam-e255-gap-fixed-cardinality-grade
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:05:00
set -euo pipefail
umask 077
stage=$(cd "${1:?registered E255 stage}" && pwd)
work=$(cd "${2:?existing private output parent}" && pwd)
manifest=${3:?E255 stage manifest SHA-256}
shift 3
e209=/blue/bala1s/rvalle1/kam_e209_gap_independent_20261202_v1
cd "$stage"
printf '%s  %s\n' "$manifest" E255_STAGE.sha256 | sha256sum -c --quiet
sha256sum -c E255_STAGE.sha256 --quiet
sha256sum -c E248_STAGE.sha256 --quiet
sha256sum -c E236_STAGE.sha256 --quiet
sha256sum -c E236_PROSPECTIVE.sha256 --quiet
sha256sum -c E209_READER_STAGE.sha256 --quiet
sha256sum -c E191_READER_INPUTS.sha256 --quiet
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python -B grade_e255.py --e209 "$e209" --output "$work/run-$SLURM_JOB_ID" "$@"

#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-milan
#SBATCH --job-name=kam-e225-lambada-causal-grade
#SBATCH --time=00:06:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
set -euo pipefail
umask 077
source_stage=$1
edit=$2
prior=$3
shift 3
cd "$source_stage"
sha256sum -c E225_STAGE.sha256 --quiet
sha256sum -c PRE_GENERATED_E225.sha256 --quiet
(cd "$edit" && sha256sum -c E222_STAGE.sha256 --quiet)
(cd "$prior" && sha256sum -c E214_STAGE.sha256 --quiet && sha256sum -c E200_GRADER.sha256 --quiet)
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$edit:$prior"
exec python -B grade_e225.py "$@"

#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-milan
#SBATCH --job-name=kam-e180-sealed-grade
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:05:00
set -euo pipefail
umask 077
stage=$(cd "${1:?registered E180 code stage required}" && pwd)
score="${2:?sealed score directory required}"
seal="${3:?score seal SHA-256 required}"
roles="${4:?separate private group label file required}"
out="${5:?new aggregate file required}"
cd "$stage"
sha256sum -c SOURCES.sha256 --quiet
test "$(sha256sum "$score/score-seal.json" | cut -c1-64)" = "$seal"
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$stage"
exec python -B grade.py --run "$score" --seal "$seal" --roles "$roles" --output "$out"

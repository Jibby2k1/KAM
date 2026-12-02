#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-milan
#SBATCH --job-name=kam-e197-sealed-grade
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:05:00
set -euo pipefail
umask 077
stage=${1:?source stage}
gold_pin=${2:?private scorer map SHA}
term_pin=${3:?terminal SHA}
shift 3
role=${1:?role}
run=${2:?sealed run}
gold=${5:?private scorer map}
test "$(sha256sum "$run/terminal.json" | cut -d' ' -f1)" = "$term_pin"
test "$(sha256sum "$gold" | cut -d' ' -f1)" = "$gold_pin"
cd "$stage"
sha256sum -c SOURCES.sha256 --quiet
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec bash grade_local.sh "$@"

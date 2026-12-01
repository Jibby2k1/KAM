#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-milan
#SBATCH --job-name=kam-e177-sealed-grade
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:05:00
set -euo pipefail
umask 077
stage=$1
score_run=$2
seal=$3
grade_stage=$4
cd "$stage"
sha256sum -c SOURCES.sha256 --quiet
test "$(sha256sum "$score_run/score-seal.json" | cut -c1-64)" = "$seal"
test "$(sha256sum "$grade_stage/grade_v2.py" | cut -c1-64)" = 1d579cbccd4c85305543da3b6761f499d8e8e3e628c030d0f9b80e368ab65e98
test "$(sha256sum "$grade_stage/private-groups.json" | cut -c1-64)" = d51d0647b61c6fc76115f8e111186d7ca1e00125e8445e6d3d000b221f615405
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$stage"
exec python -B "$grade_stage/grade_v2.py" --run "$score_run" --seal "$seal" \
  --roles "$grade_stage/private-groups.json" --output "$grade_stage/aggregate-${SLURM_JOB_ID:?}.json"

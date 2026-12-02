#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-milan
#SBATCH --job-name=kam-e203-edition-mask
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:05:00
set -euo pipefail
umask 077
work=$1
base=$2
man=$3
run="$base/result-dev/dev-run-53745093"
grade="$base/grade-after-dev-seal-v1"
cd "$work"
test "$(sha256sum LOCK.sha256 | cut -d' ' -f1)" = "$man"
sha256sum -c LOCK.sha256 --quiet
(cd "$base/source" && sha256sum -c SOURCES.sha256 --quiet)
module load pytorch/2.8.0
export PYTHONPATH="$base/source" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python -B grade_guard.py --run "$run" --source "$base/dev-materialized/source-receipt.json" --gold "$grade/dev-materialized/scorer-private/labels.json" --dev-decision "$grade/decision.json" --output "$work/aggregate.json"

#!/usr/bin/env bash
#SBATCH --job-name=kam-maven-history
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00

set -euo pipefail
umask 077
unset PYTHONOPTIMIZE

[[ $# -ge 3 && $2 =~ ^[0-9a-f]{64}$ ]]
stage=$1
manifest_sha=$2
shift 2
[[ -d "$stage" && ! -L "$stage" && $(stat -c %u:%a "$stage") == "$(id -u):700" ]]
cd -- "$stage"
printf '%s  %s\n' "$manifest_sha" SOURCE.sha256 | sha256sum -c --quiet
sha256sum -c --quiet SOURCE.sha256

source "/blue/uf-dsi/$USER/venvs/kam/bin/activate"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ARROW_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -B fixture_project_maven_history.py
python -B fixture_census_maven.py
exec python -B project_maven_history.py "$@"

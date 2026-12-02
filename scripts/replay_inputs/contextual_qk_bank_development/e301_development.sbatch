#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --job-name=kam-e301-qk-development
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
manifest=$2
work=$(cd "$3" && pwd)
canary=$4
canary_pin=$5
output=$6
cd "$stage"
printf '%s  E301_STAGE.sha256\n' "$manifest" | sha256sum -c --quiet
sha256sum -c E301_STAGE.sha256 --quiet
source e301_env.sh
exec python -B evaluate_e301.py --plan-pin "$E301_PLAN" --work "$work" --canary "$canary" \
  --canary-pin "$canary_pin" --output "$output" development

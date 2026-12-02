#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --job-name=kam-e363-cpu-reduce
set -euo pipefail
umask 077

[[ $# -eq 8 ]]
stage=$(cd "$1" && pwd)
manifest=$2
[[ "$manifest" =~ ^[a-f0-9]{64}$ ]]
stage_manifest="$stage/E363_REDUCER.sha256"
[[ "$(sha256sum "$stage_manifest" | cut -d' ' -f1)" == "$manifest" ]]
module load pytorch/2.8.0

if ! command -v python3 >/dev/null; then exit 2; fi
exec python3 -I -B "$stage/reduce_e363.py" \
    --reducer-manifest-sha256 "$manifest" --parent-development "$3" --prepared "$4" \
    --canary "$5" --canary-sha256 "$6" --cells "$7" --output "$8"

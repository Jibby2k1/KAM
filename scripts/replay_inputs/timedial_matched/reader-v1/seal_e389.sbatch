#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:08:00
#SBATCH --job-name=kam-timedial-seal-e389
set -euo pipefail
umask 077
root=$1
stage_sha=$2
receipt_sha=$3
cd "$root/stage-v1"
printf '%s  E389_STAGE.sha256\n' "$stage_sha" | sha256sum -c --quiet
sha256sum -c --quiet E389_STAGE.sha256
exec python3 -B seal_e389.py --blind "$root/blind" --results "$root/results-v1" \
  --stage-sha256 "$stage_sha" --receipt-sha256 "$receipt_sha" --output "$root/qualification-v1.safe.json"

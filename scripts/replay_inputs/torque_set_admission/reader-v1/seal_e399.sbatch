#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-default,hpg-milan,hpg-turin
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:08:00
#SBATCH --job-name=kam-torque-seal-e399
set -euo pipefail
umask 077
root=$1
stage_sha=$2
receipt_sha=$3
cd "$root/reader-v1"
printf '%s  E399_READER.sha256\n' "$stage_sha" | sha256sum -c --quiet
sha256sum -c --quiet E399_READER.sha256
exec python3 -B seal_e399.py --blind "$root/blind" --results "$root/results-v1" \
  --stage-sha256 "$stage_sha" --receipt-sha256 "$receipt_sha" --output "$root/qualification.safe.json"

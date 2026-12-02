#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --qos=uf-dsi
#SBATCH --cpus-per-task=4
#SBATCH --mem=2G
#SBATCH --time=00:12:00
#SBATCH --job-name=kam-e436-reader-backbone-integrity
set -euo pipefail
umask 077
root=$1
cd "$root/model-audit-v1"
printf '%s  fingerprint_model_e436.py\n' "$2" | sha256sum -c --quiet
module load pytorch/2.8.0
exec python -B fingerprint_model_e436.py --output "$root/frozen-model.safe.json"

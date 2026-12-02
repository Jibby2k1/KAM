#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-milan
#SBATCH --job-name=kam-e226-gap-timing-audit
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
set -euo pipefail
umask 077
root=${1:?existing remote E226 root}
d=${2:?audit output parent}
cd "$d"
printf '%s  %s\n' 78b7a8001659d1ebaed1f7c9e829642231ad8600337c667d2c2f26ee8ff8cd9f audit_receipt_geometry.py | sha256sum -c --quiet
term="$root/grade-after-array-v1/terminals.json"
pin=$(sha256sum "$term" | cut -d' ' -f1)
module load pytorch/2.8.0
exec python -B audit_receipt_geometry.py --index "$term" --index-sha "$pin" --output "$d/report.json"

#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:06:00
#SBATCH --job-name=kam-e376-reduce
set -euo pipefail
umask 077
root=$1
pin=9431576e83f95f47b153accd5fa1ad88be9a047a11818514ba93ed5d9e7223d7
stage=f5e630489f8c62e9f5bb1e33ae0d1d29f9dd29260c9f1a9cfb01888d7cf47b6c
e340=/blue/uf-dsi/rvalle1/kam_e340_factor_balance_20261202_v1
e374=/blue/uf-dsi/rvalle1/kam_e374_clone_radial_20261202_v1
cd "$root/reducer-v1"
printf '%s  E376_REDUCER.sha256\n' "$pin" | sha256sum -c --quiet
sha256sum -c --quiet E376_REDUCER.sha256
exec python3 -B reduce_e376.py --prepared "$e340/prepared-v1.safe.json" \
  --parent-development "$e340/development-v1.safe.json" --canary "$e374/generated-v1.safe.json" \
  --cells "$root/fit-v1" --output "$root/development-v1.safe.json" \
  --stage-manifest-sha256 "$stage" --reducer-manifest-sha256 "$pin"

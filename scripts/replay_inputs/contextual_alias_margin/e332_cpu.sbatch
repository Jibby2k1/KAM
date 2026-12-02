#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:06:00
#SBATCH --job-name=kam-e332-verify
set -euo pipefail
umask 077
cd "$(cd "$1" && pwd)"
pin=$2
phase=$3
shift 3
case "$phase" in authorize|reduce) ;; *) exit 22 ;; esac
printf '%s  E332_STAGE.sha256\n' "$pin" | sha256sum -c --quiet
sha256sum -c --quiet E332_STAGE.sha256
source parent_e322/e301/e301_env.sh
exec python -B run_e332.py --stage-pin "$pin" "$phase" "$@"

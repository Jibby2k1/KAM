#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-milan
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:12:00
#SBATCH --job-name=kam-six-skill-audit
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
source=/blue/bala1s/rvalle1/kam_extended_acquisition_dec01_v1
cd "$stage"
printf '%s  E004_AGGREGATE_STAGE.sha256\n' "$2" | sha256sum -c --quiet
sha256sum -c E004_AGGREGATE_STAGE.sha256 --quiet
printf '%s  %s\n' bd891194c7458f9d3d5ca0f91d490bb3612733549e56ebdb15347eaac3121d33 "$source/manifest.json" | sha256sum -c --quiet
# Reuse the exact dependency roots from the completed original fit launcher.
qasper=/blue/bala1s/rvalle1/kam_qasper_sufficiency_nov29_v1
transfer=/blue/bala1s/rvalle1/kam_local_mixer_transfer_dec01_v1
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$source:$source/scripts:$transfer:$qasper:$qasper/control:$stage:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
test ! -e "$3"
python -B "$stage/summarize_kam_extended_acquisition.py" "$source" "$3"
sha256sum "$3"

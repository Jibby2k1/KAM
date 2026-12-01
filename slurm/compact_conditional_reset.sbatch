#!/usr/bin/env bash
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_conditional_reset_compact_dec01_v1"
reference="$root/kam_conditional_reset_dec01_v1"
controls="$root/kam_markov_switching_dec01_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
transfer="$root/kam_local_mixer_transfer_dec01_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$reference:$controls:$transfer:$qasper:$qasper/control:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec python -B benchmark_kam_compact_conditional_reset.py "$reference/manifest.json" "$stage/summary.json"

#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=18G
#SBATCH --time=00:30:00
#SBATCH --job-name=kam-native-placement
#SBATCH --output=logs/placement-%A_%a.out
#SBATCH --error=logs/placement-%A_%a.err

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_native_flash_placement_dec01_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
transfer="$root/kam_local_mixer_transfer_dec01_v1"
model="$root/kam_llama3_factorial_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$stage/scripts:$transfer:$qasper:$qasper/control:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "${1:-score}" == validate ]]; then
  export CUDA_VISIBLE_DEVICES=""
  python -B scripts/eval_kam_native_flash_placement.py fixture "$stage"
  exec timeout 30s python -B scripts/eval_kam_native_flash_placement.py validate "$stage"
fi
sites=(far middle near)
index="${SLURM_ARRAY_TASK_ID:?}"
if (( index < 0 || index >= ${#sites[@]} )); then
  printf 'Unexpected task index %s\n' "$index" >&2
  exit 2
fi
exec python -B scripts/eval_kam_native_flash_placement.py score "$stage" --root "$model" --placement "${sites[index]}"

#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --job-name=kam-routed-controls
#SBATCH --output=logs/fit-%A_%a.out
#SBATCH --error=logs/fit-%A_%a.err

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_mixed_routed_baselines_dec01_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
transfer="$root/kam_local_mixer_transfer_dec01_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$stage/scripts:$transfer:$qasper:$qasper/control:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "${1:-fit}" == smoke ]]; then
  export CUDA_VISIBLE_DEVICES=""
  exec timeout 30s python -B scripts/kam_mixed_routed_baselines.py smoke "$stage"
fi
seeds=(944137 944143 944153 944161 944171)
arms=(K1 PKM MoE T1)
index="${SLURM_ARRAY_TASK_ID:?}"
if (( index < 0 || index >= ${#seeds[@]} * ${#arms[@]} )); then
  printf 'Unexpected task index %s\n' "$index" >&2
  exit 2
fi
exec python -B scripts/kam_mixed_routed_baselines.py run "$stage" --device cuda \
  --seed "${seeds[index/4]}" --arm "${arms[index%4]}"

#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:15:00
set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_guided_curriculum_dec01_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
transfer="$root/kam_local_mixer_transfer_dec01_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$stage/scripts:$transfer:$qasper:$qasper/control:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
seeds=(1009121 1009131 1009153 1009169 1009177)
arms=(K1 T1)
index="${SLURM_ARRAY_TASK_ID:?}"
exec python -B scripts/kam_guided_curriculum.py fit "$stage" --seed "${seeds[index/2]}" --arm "${arms[index%2]}"

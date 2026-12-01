#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:30:00

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_mixed_acquisition_dec01_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
transfer="$root/kam_local_mixer_transfer_dec01_v1"
seeds=(658621 658639 658663)
arms=(T0 T1 K0 K1)
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$stage/scripts:$transfer:$qasper:$qasper/control:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
i="$SLURM_ARRAY_TASK_ID"
exec python -B scripts/kam_mixed_capability_acquisition.py fit "$stage" --seed "${seeds[i/4]}" --arm "${arms[i%4]}"

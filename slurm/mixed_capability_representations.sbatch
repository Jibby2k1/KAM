#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:15:00

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_mixed_acquisition_repr_dec01_v2"
fits="$root/kam_mixed_acquisition_dec01_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
transfer="$root/kam_local_mixer_transfer_dec01_v1"
seeds=(658621 658639 658663)
arms=(T0 T1 K0 K1)
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$fits:$fits/scripts:$stage:$transfer:$qasper:$qasper/control:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
i="$SLURM_ARRAY_TASK_ID"
exec python -B analyze_kam_mixed_representations.py "$stage" "$fits" "${arms[i%4]}" "${seeds[i/4]}"

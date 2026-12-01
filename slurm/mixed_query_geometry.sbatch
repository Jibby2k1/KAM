#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:25:00

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_mixed_query_geometry_dec01_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
transfer="$root/kam_local_mixer_transfer_dec01_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$stage/scripts:$transfer:$qasper:$qasper/control:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
seeds=(761043 761057 761063)
kernels=(dot-raw dot-unit radial-raw dense-reference)
i="$SLURM_ARRAY_TASK_ID"
exec python -B scripts/kam_mixed_query_geometry.py run "$stage" --seed "${seeds[i/4]}" --kernel "${kernels[i%4]}"

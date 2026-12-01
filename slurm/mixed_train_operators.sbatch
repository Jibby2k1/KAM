#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:10:00

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_mixed_train_operators_dec01_v2"
launch_manifest="$stage/source-train-launch-manifest.json"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
transfer="$root/kam_local_mixer_transfer_dec01_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$stage/scripts:$transfer:$qasper:$qasper/control:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B scripts/profile_kam_mixed_train_operators.py preflight "$stage" --prior "$launch_manifest"
seeds=(917591 917593 917611)
arms=(T1 K1 T1 K1)
modes=(eager graph graph eager)
for i in "${!seeds[@]}"; do
    for j in 0 1 2 3; do
        c=$(( (i + j) % 4 ))
        python -B scripts/profile_kam_mixed_train_operators.py run "$stage" --prior "$launch_manifest" --seed "${seeds[$i]}" --arm "${arms[$c]}" --mode "${modes[$c]}"
    done
done

for i in "${!seeds[@]}"; do
    for j in 0 1 2 3; do
        c=$(( (i + j) % 4 ))
        if python -B scripts/profile_kam_mixed_train_operators.py run "$stage" --prior "$launch_manifest" --seed "${seeds[$i]}" --arm "${arms[$c]}" --mode "${modes[$c]}" --trace; then
            continue
        else
            printf 'Profiler worker failed for %s %s %s with exit code %s\n' "${seeds[$i]}" "${arms[$c]}" "${modes[$c]}" "$?" >&2
        fi
    done
done

#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
source=$2
index=${SLURM_ARRAY_TASK_ID:?Missing Slurm array index}
[[ $index =~ ^[0-7]$ ]]

start=$((8 * index))
stop=$((start + 8))
result="$stage/fit-$index.private.npz"
[[ ! -e $result ]]
exec bash "$stage/run_locked_role.sbatch" "$stage" build_fit_tape "$source" fit "$result" \
    --start "$start" --stop "$stop"

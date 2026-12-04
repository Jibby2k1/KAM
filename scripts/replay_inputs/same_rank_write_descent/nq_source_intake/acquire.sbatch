#!/bin/bash
#SBATCH --job-name=nq-write-source-objects
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
[[ $# == 1 && "$1" =~ ^[a-f0-9]{64}$ ]]
[[ "${SLURM_JOB_PARTITION:?}" == hpg-default && -z "${SLURM_JOB_GPUS:-}" ]]
root=/blue/uf-dsi/$USER
stage=$SLURM_SUBMIT_DIR
[[ "$stage" == "$root/kam_nq_write_learning_source_v1" && -O "$stage" && ! -L "$stage" ]]
authority="$root/kam_nq_publisher_train_hf_v1/hf/hf-default-train.authority.v2.json"
objects="$root/kam_nq_write_learning_source_members_v1"
cd "$stage"
printf '%s  SOURCE.sha256\n' "$1" | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
if [[ ! -e "$objects" && ! -L "$objects" ]]; then
    mkdir -m 700 "$objects"
    chmod g-s "$objects"
fi
module load pytorch/2.8.0
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
exec python -BWerror acquire_members.py --authority "$authority" --directory "$objects"

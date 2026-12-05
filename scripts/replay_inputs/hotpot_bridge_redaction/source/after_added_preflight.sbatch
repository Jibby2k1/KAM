#!/bin/bash
set -euo pipefail
umask 077
[[ $# == 2 && "${SLURM_JOB_PARTITION:?}" == hpg-default && "${SLURM_JOB_ACCOUNT:?}" == uf-dsi ]]
stage=${SLURM_SUBMIT_DIR:?}
cd "$stage"
printf '%s  %s\n' "$1" SOURCE.sha256 "$2" source/add_verified_expansions.py | sha256sum --strict --quiet -c
history=$(python3 -B "$stage/source/add_verified_expansions.py")
key=$(sha256sum authority/source.key | cut -d " " -f 1)
exec bash "$stage/source/run_preflight.sbatch" "$1" "$history" "$key"

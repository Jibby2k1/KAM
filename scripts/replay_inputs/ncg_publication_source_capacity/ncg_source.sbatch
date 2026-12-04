#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH

[[ $# -ge 3 && "$1" =~ ^(acquire|syntax)$ && "$2" =~ ^[a-f0-9]{64}$ && "$3" =~ ^[a-f0-9]{64}$ ]]
[[ "${SLURM_JOB_PARTITION:?}" == hpg-default && -z "${SLURM_JOB_GPUS:-}" ]]
phase=$1
stage=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
output=$base/kam_ncg_publication_source_data_v1
cd "$stage"
printf '%s  %s\n' "$2" SOURCE.sha256 "$3" SOURCE_TERMS.json | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
[[ -d "$output" && -O "$output" && ! -L "$output" && $(stat -c %a "$output") == 700 ]]

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONPATH="$stage"
common=(--metadata "$stage" --protocol "$stage/PROSPECT.md"
  --protocol-sha256 fd06bae290bb1a9d1fd91746c3d773bf65f4796da6f1e09159acac684311291c
  --lock-sha256 11f0a981138543f8894e1b21e38d9cb558f7b66c8dcb39eebae613f7acaf1faa
  --rights "$stage/SOURCE_TERMS.json" --rights-sha256 "$3" --owner-root "$output")
python -B -W error fixture_ncg.py >&2
case "$phase" in
  acquire)
    [[ $# == 3 ]]
    exec python -B -W error acquire_ncg.py "${common[@]}" --jobs 4
    ;;
  syntax)
    [[ $# == 4 && "$4" =~ ^[a-f0-9]{64}$ ]]
    exec python -B -W error ncg_source_census.py "${common[@]}" --snapshot-sha256 "$4" --syntax-only
    ;;
esac

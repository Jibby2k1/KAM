#!/bin/bash
set -euo pipefail
umask 077
[[ $# -ge 2 && "$2" =~ ^[a-f0-9]{64}$ ]]
phase=$1
stage_sha=$2
shift 2
stage=${SLURM_SUBMIT_DIR:?}
job=${SLURM_JOB_ID:?}
base=/blue/uf-dsi/$USER
protocol=8202933d7b2d31e6f2e4e9409d1459cdce2147f8fa43ac08185538d796fe1f4c
[[ "$job" =~ ^[1-9][0-9]*$ && ${SLURM_JOB_PARTITION:?} == hpg-default && ${SLURM_JOB_ACCOUNT:?} == uf-dsi ]]
[[ -z ${SLURM_JOB_GPUS:-} && ${SLURM_GPUS_ON_NODE:-0} == 0 ]]
[[ -d "$stage" && ! -L "$stage" && -O "$stage" && $(stat -c '%a' "$stage") == 700 ]]
cd "$stage"
printf '%s  %s\n' "$stage_sha" SOURCE.sha256 "$protocol" PROSPECT.md | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
source "$base/venvs/kam/bin/activate"
unset PYTHONHOME PYTHONOPTIMIZE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$stage:$stage/authority"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
release="$stage/$phase-$job"
common=(--stage "$stage" --stage-manifest-sha256 "$stage_sha" --protocol-sha256 "$protocol" --job "$job" --output "$release"
  --twowiki "$base/kam_twowiki_neighbor_replication_v1/projection-54146615")

case "$phase" in
    forecast)
        [[ $# == 0 ]]
        mkdir -m 700 "$release"
        chmod g-s "$release"
        exec python -B -W error run_forecast.py forecast "${common[@]}" \
            --hotpot "$base/kam_hotpot_neighbor_recurrence_v1/projection-54144643"
        ;;
    grade)
        [[ $# == 3 && "$1" != "$job" && "$1" =~ ^[1-9][0-9]*$ && "$2" =~ ^[a-f0-9]{64}$ && "$3" =~ ^[a-f0-9]{64}$ ]]
        incoming="$stage/forecast-$1"
        mkdir -m 700 "$release"
        chmod g-s "$release"
        accounting="$release/forecast-accounting.private.txt"
        sacct -X -n -P -j "$1" -o JobIDRaw,State,ExitCode,Account,Partition,AllocTRES |
            awk -F '|' -v id="$1" '$1 == id && $2 == "COMPLETED" && $3 == "0:0" && $4 == "uf-dsi" &&
              $5 == "hpg-default" && $6 ~ /(^|,)cpu=1(,|$)/ && $6 !~ /(^|,)gres\/gpu[:=]/ {count++; print}
              END {if (count != 1) exit 65}' > "$accounting"
        account_sha=$(sha256sum "$accounting" | cut -d' ' -f1)
        exec python -B -W error run_forecast.py grade "${common[@]}" --prediction-job "$1" \
          --predictions "$incoming/predictions.private.npz" "$2" --lock "$incoming/prediction-lock.private.json" "$3" \
          --accounting "$accounting" "$account_sha"
        ;;
    *) exit 64 ;;
esac

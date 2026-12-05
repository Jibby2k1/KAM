#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONPATH PYTHONOPTIMIZE
[[ $# == 2 && "${SLURM_JOB_ACCOUNT:?}" == uf-dsi && "${SLURM_JOB_PARTITION:?}" == hpg-default ]]
[[ -z "${SLURM_JOB_GPUS:-}" && "${SLURM_JOB_ID:?}" =~ ^[1-9][0-9]*$ ]]
stage=${SLURM_SUBMIT_DIR:?}
base=/blue/uf-dsi/$USER
[[ "$stage" == "$base"/kam_hotpot_binding_history_join_v1.* ]]
cd "$stage"
for d in "$stage" "$stage/authority" "$stage/logs" "$stage/results"; do
    [[ -d "$d" && ! -L "$d" && -O "$d" && "$(stat -c %a "$d")" == 700 ]]
done
printf '%s  %s\n' "$1" SOURCE.sha256 "$2" authority/dev-join.private.json \
    326786044606fbbecb28f05df46f0f1a71c1c9ca908242bd31ba182f1962b74d authority/binding-history.private.json \
    | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
source "$base/venvs/kam/bin/activate"
export PYTHONPATH="$stage" PYTHONHASHSEED=0 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ARROW_NUM_THREADS=1
python -B fixture_join_publisher.py >&2
out="$stage/results/join-$SLURM_JOB_ID"
mkdir -m 700 "$out"
exec python -B join_publisher.py union --partial authority/binding-history.private.json \
    --dev authority/dev-join.private.json --dev-sha "$2" --out "$out" \
    --train-0 "/blue/bala1s/$USER/kam_long_hotpot_transfer_nov28_v1/hotpot-train-0.parquet" \
    --train-1 "$base/kam_hotpot_evidence_token_source_v1/hotpot-train-1.parquet"

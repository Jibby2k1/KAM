#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$1
pin=$2
device=$3
source_cases=/blue/uf-dsi/rvalle1/kam_e432_ranker_cache_20261202_v1/cases-v1
cd "$root/source-v1"
printf '%s  E439_STAGE.sha256\n' "$pin" | sha256sum -c --quiet
sha256sum -c --quiet E439_STAGE.sha256
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -m 700 "$root/$device-v1"
python -B fixture_e439.py --device "$device" > "$root/$device-v1/generated-fixture.safe.json"
python -B benchmark_e439.py --stage-sha256 "$pin" --device "$device" --case all --output "$root/$device-v1/generated.safe.json"
for role in finqa-test contractnli-test; do
 python -B benchmark_e439.py --stage-sha256 "$pin" --device "$device" --native-role "$role" --owner-input "$source_cases/$role/benchmark.private.npz" --output "$root/$device-v1/$role.safe.json"
done

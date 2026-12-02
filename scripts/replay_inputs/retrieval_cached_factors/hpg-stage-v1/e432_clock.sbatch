#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$1
stage=$2
device=$3
label=$4
cd "$root/source-v1"
printf '%s  E432_STAGE.sha256\n' "$stage" | sha256sum -c --quiet
sha256sum -c --quiet E432_STAGE.sha256
module load pytorch/2.8.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
if [ "$device" = cuda ]; then nvidia-smi --query-gpu=name,memory.total --format=csv; fi
mkdir -m 700 "$root/results-$label"
python -B benchmark_e432.py --stage-sha256 "$stage" --case all --device "$device" --output "$root/results-$label/generated.safe.json"
for role in finqa-test contractnli-test; do
 p="$root/cases-v1/$role"
 id=$(python -B -c 'import json,sys;print(json.load(open(sys.argv[1]))["owner_npz_sha256"])' "$p/provenance.safe.json")
 cp_sha=$(python -B -c 'import json,sys;print(json.load(open(sys.argv[1]))["canonical_case_sha256"])' "$p/canonical.safe.json")
 python -B benchmark_e432.py --stage-sha256 "$stage" --owner-input "$p/benchmark.private.npz" --input-sha256 "$id" \
  --canonical-case-sha256 "$cp_sha" --device "$device" --output "$root/results-$label/$role.safe.json"
done

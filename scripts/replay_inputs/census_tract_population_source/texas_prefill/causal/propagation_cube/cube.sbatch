#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH

[[ $# == 2 ]]
stage_pin=$1
wrapper_pin=$2
for pin in "$stage_pin" "$wrapper_pin"; do [[ "$pin" =~ ^[0-9a-f]{64}$ ]]; done
protocol_pin=84cb06a86b8ba2afd07b76dee548a85d0478dd5484ebbf00d80bd4901235bd2e
[[ "${SLURM_JOB_ID:?}" =~ ^[1-9][0-9]*$ && "${SLURM_ARRAY_JOB_ID:?}" =~ ^[1-9][0-9]*$ ]]
[[ "${SLURM_ARRAY_TASK_ID:?}" =~ ^[012]$ && "${SLURM_ARRAY_TASK_COUNT:?}" == 3 ]]
[[ "${SLURM_ARRAY_TASK_MIN:?}" == 0 && "${SLURM_ARRAY_TASK_MAX:?}" == 2 ]]
[[ "${SLURM_JOB_PARTITION:?}" == hpg-rtx6000 ]]
case "${SLURM_JOB_ACCOUNT:?}" in
    joel.harley|uf-dsi) ;;
    *) exit 2 ;;
esac

base=/blue/uf-dsi/$USER
stage=${SLURM_SUBMIT_DIR:?}
[[ "$stage" == "$base"/kam_texas_propagation_cube_v1.* ]]
for directory in "$stage" "$stage/logs" "$stage/results" "$stage/propagation-worker"; do
    [[ -d "$directory" && -O "$directory" && ! -L "$directory" && "$(stat -c %a "$directory")" == 700 ]]
done
blind=$stage/propagation-worker
issuance=$blind/issuance.safe.json
wire=$blind/wire.private.json
propagation_grade=$stage/prior-propagation-grade.safe.json
partition_grade=$stage/prior-partition-grade.safe.json
issuance_pin=887d6a9acaeae1a6791d8b98c3daea79545d2ad19fdacf162c44deac05e8bb99
wire_pin=59bdaa07e3dd30cf78b2830b47da1fc4be1da98e3a5b65da337a6d90ade2d222
for file in "$wire" "$issuance" "$propagation_grade" "$partition_grade"; do
    [[ -f "$file" && -O "$file" && ! -L "$file" && "$(stat -c %a "$file")" == 600 ]]
done

previous=$base/kam_texas_propagation_native_v1.aJsZ895l
partition=$base/kam_texas_propagation_partition_v1.lAzSe9ne
prior=$base/kam_texas_layer8_replication_native_v1.d5f63lQp
dose=$base/kam_nq_source_matched_dose_v1
span=$base/kam_nq_source_span_transport_v1
up=$base/kam_nq_upstream_native_v1
native=$base/kam_wikisql_singleton_reader_stock_stage_v1/run_stock.py
model=/blue/bala1s/$USER/kam_llama3_factorial_v1
cd "$stage"
printf '%s  %s\n' "$wrapper_pin" cube.sbatch "$protocol_pin" PROSPECT.md "$stage_pin" SOURCE.sha256 \
    "$issuance_pin" "$issuance" "$wire_pin" "$wire" \
    eac052e2a9c163e485db495f7e28dbf9359e3044debeedb9096dd241d426c9f5 "$propagation_grade" \
    950d4b4e97b5a603d60b39d132e01d8a5f5381dd830a1303390a430b972f3110 "$partition_grade" \
    45646fe62638078444d519113c95a4b24a8dc6be7afc5a8f024e8aac285f0b0d "$previous/SOURCE.sha256" \
    968126aba767baed709796f9d35b0ae61f0cca01c636e184720404badc1fb880 "$partition/SOURCE.sha256" \
    5e00d599ebce5a02c0c017c7323ff08f1a320635f3079af80de0a204160550a4 "$native" \
    49fdcba8079106b97a95c2dfeb174dbb13d5fc2e12cf94d105660652d2a83926 "$prior/wire_contract.py" \
    7b8a873761ba7015fd8477c20f4f3bed829cb1bca7e1a689a37f473670190825 "$prior/residual_core.py" \
    243451aef4525868336082ded88eef2a7a4f3df1532b99b714ed5707505a3ec5 "$dose/matched_source_dose.py" \
    9b9ba2b42524246fb2df1b51de3d894163c01800ac6b272709622f8b53d5991a "$span/span_exchange.py" \
    7d982681f013fe6656c06064240b5ea441c8bd38acb48784e5eb9f0ac1975a9c "$up/up_exchange.py" \
    | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
(cd "$previous" && sha256sum --strict --quiet -c SOURCE.sha256)
(cd "$partition" && sha256sum --strict --quiet -c SOURCE.sha256)

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$partition:$previous:$prior:$dose:$span:$up"
python -BWerror "$stage/fixture_cube.py" --native "$native" >&2
exec python -BWerror "$stage/run_cube.py" --wire "$wire" --wire-sha256 "$wire_pin" \
    --issuance "$issuance" --issuance-sha256 "$issuance_pin" --native-helper "$native" \
    --protocol "$stage/PROSPECT.md" --protocol-sha256 "$protocol_pin" \
    --stage-manifest "$stage/SOURCE.sha256" --stage-sha256 "$stage_pin" --model-root "$model" \
    --propagation-stage "$previous" --propagation-grade "$propagation_grade" \
    --partition-stage "$partition" --partition-grade "$partition_grade" --shard-index "$SLURM_ARRAY_TASK_ID"

#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH

[[ $# == 2 ]]
stage_pin=$1
[[ "$stage_pin" =~ ^[0-9a-f]{64}$ ]]
shift=$2
[[ "$shift" =~ ^[0-3]$ ]]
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
[[ "$stage" == "$base"/kam_georgia_position_gpu_v1.* ]]
old="$base/kam_georgia_cube_native_v1.csZyY9r7"
for directory in "$stage" "$stage/logs" "$stage/results" "$old/georgia-worker"; do
    [[ -d "$directory" && -O "$directory" && ! -L "$directory" && "$(stat -c %a "$directory")" == 700 ]]
done
blind=$old/georgia-worker
issuance=$blind/issuance.safe.json
wire=$blind/wire.private.json
issuance_pin=d9775fbe38856be4ab4035f4f7f2878ce7645ce1ac42858b991a4d5514bb0a3f
wire_pin=dcd512116cfc44a25b6369dbc9a0f4f348eb47d1c2aa7f0a2440e72117749dce
for file in "$wire" "$issuance"; do
    [[ -f "$file" && -O "$file" && ! -L "$file" && "$(stat -c %a "$file")" == 600 ]]
done

transport=$base/kam_texas_propagation_cube_v1.yVQcWRSX
previous=$base/kam_texas_propagation_native_v1.aJsZ895l
partition=$base/kam_texas_propagation_partition_v1.lAzSe9ne
prior=$base/kam_texas_layer8_replication_native_v1.d5f63lQp
dose=$base/kam_nq_source_matched_dose_v1
span=$base/kam_nq_source_span_transport_v1
up=$base/kam_nq_upstream_native_v1
native=$base/kam_wikisql_singleton_reader_stock_stage_v1/run_stock.py
model=/blue/bala1s/$USER/kam_llama3_factorial_v1
cd "$stage"
printf '%s  %s\n' "$stage_pin" SOURCE.sha256 \
    b0a882b068f508ddbbfc7e490663fa254798b649d164c97ed01add211556ee86 "$old/SOURCE.sha256" \
    "$issuance_pin" "$issuance" "$wire_pin" "$wire" \
    3b72fecba349a1aa2f76cbbbd859e7b0dfeae136ec8ee648d4b132869ee44dd4 "$transport/SOURCE.sha256" \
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
(cd "$old" && sha256sum --strict --quiet -c SOURCE.sha256)
(cd "$transport" && sha256sum --strict --quiet -c SOURCE.sha256)
(cd "$previous" && sha256sum --strict --quiet -c SOURCE.sha256)
(cd "$partition" && sha256sum --strict --quiet -c SOURCE.sha256)

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$stage:$old:$transport:$partition:$previous:$prior:$dose:$span:$up"
python -BWerror "$old/fixture_georgia_native.py" --native "$native" >&2
exec python -BWerror "$stage/score_positions.py" --native-helper "$native" \
    --stage-sha "$stage_pin" --model-root "$model" --blind "$blind" --out "$stage/results" \
    --shift "$shift" --shard "$SLURM_ARRAY_TASK_ID"

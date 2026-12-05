#!/bin/bash
#SBATCH --job-name=tx-partition-grade
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH

[[ $# == 14 ]]
wrapper_pin=$1
owner_pin=$2
array_job=$3
array_account=$4
native_stage=$5
shift 5
prior_owner_pin=2109f06eec7a046bf7f44e2480688935bceb20f0704c50ec1df920571dd236eb
native_stage_pin=968126aba767baed709796f9d35b0ae61f0cca01c636e184720404badc1fb880
prior_native_stage_pin=45646fe62638078444d519113c95a4b24a8dc6be7afc5a8f024e8aac285f0b0d
prior_grade_pin=eac052e2a9c163e485db495f7e28dbf9359e3044debeedb9096dd241d426c9f5
protocol=65d75168000f241d4522f765315776dae3b14e72fe4f6caeb93477df7f759ca1
wire_pin=59bdaa07e3dd30cf78b2830b47da1fc4be1da98e3a5b65da337a6d90ade2d222
issuance_pin=887d6a9acaeae1a6791d8b98c3daea79545d2ad19fdacf162c44deac05e8bb99

is_pin() { [[ "$1" =~ ^[a-f0-9]{64}$ ]]; }
is_job() { [[ "$1" =~ ^[1-9][0-9]*$ ]]; }
check_file() { printf '%s  %s\n' "$2" "$1" | sha256sum --strict --quiet -c; }
check_manifest() (
    cd "$1"
    check_file "$2" "$3"
    sha256sum --strict --quiet -c "$2"
)
owner_directory() {
    [[ -d "$1" && -O "$1" && ! -L "$1" && "$(stat -c '%a' "$1")" =~ ^(700|2700)$ ]]
}

is_pin "$wrapper_pin"
is_pin "$owner_pin"
is_job "$array_job"
is_job "${SLURM_JOB_ID:?}"
[[ "$array_account" == joel.harley || "$array_account" == uf-dsi ]]
[[ "${SLURM_JOB_PARTITION:?}" == hpg-default && "${SLURM_JOB_ACCOUNT:?}" == uf-dsi && -z "${SLURM_JOB_GPUS:-}" ]]
tasks=()
for index in 0 1 2; do
    [[ "$1" == "$index" ]]
    is_job "$2"
    is_pin "$3"
    tasks+=(--worker "$1" "$2" "$3")
    shift 3
done

base=/blue/uf-dsi/$USER
stage=${SLURM_SUBMIT_DIR:?}
[[ "$stage" == "$base"/kam_texas_partition_owner_grade_v1.* && "$native_stage" == "$base"/kam_texas_propagation_partition_v1.* ]]
for directory in "$stage" "$stage/logs" "$stage/results" "$native_stage" "$native_stage/results"; do
    owner_directory "$directory"
done
prior_owner=$base/kam_texas_propagation_owner_grade_v2
prior_propagation=$base/kam_texas_propagation_native_v1.aJsZ895l
source_role=$base/kam_texas_propagation_source_v1.rbPKaJDb/results/texas-propagation-source-54269179
source=$base/kam_census_tract_population_source_v1
projection=$base/kam_census_tract_population_projection_v2
ohio=$base/kam_census_ohio_role_v1
ohio_stock=$base/kam_census_ohio_stock_v2
ohio_formats=$base/kam_census_ohio_formats_role_v1
previous_texas=$base/kam_census_texas_prefill_source_v1.49XV0Vzb
causal_source=$base/kam_census_texas_causal_source_v1.GsJiC8PY
replication_source=$base/kam_texas_layer8_replication_source_v1.kADo4ndZ
prior_native=$base/kam_texas_layer8_replication_native_v1.d5f63lQp
dose=$base/kam_nq_source_matched_dose_v1
span=$base/kam_nq_source_span_transport_v1
up=$base/kam_nq_upstream_native_v1
native=$base/kam_wikisql_singleton_reader_stock_stage_v1/run_stock.py
model=/blue/bala1s/$USER/kam_llama3_factorial_v1
issuance=$source_role/issuance.safe.json
wire=$source_role/propagation-worker/wire.private.json

check_file "$stage/grade_partition.sbatch" "$wrapper_pin"
check_manifest "$stage" SOURCE.sha256 "$owner_pin"
check_manifest "$native_stage" SOURCE.sha256 "$native_stage_pin"
check_file "$native_stage/PROSPECT.md" "$protocol"
check_file "$native_stage/prior-grade.safe.json" "$prior_grade_pin"
check_manifest "$prior_owner" SOURCE.sha256 "$prior_owner_pin"
check_manifest "$prior_propagation" SOURCE.sha256 "$prior_native_stage_pin"
check_file "$issuance" "$issuance_pin"
check_file "$wire" "$wire_pin"
check_manifest "$prior_native" SOURCE.sha256 f81eabbc93f279fe855a14647e25d464b840dff491453dde6f9063d92461264b
check_manifest "$source" SOURCE.sha256 c5b0c0ace6017c4946f11b127fb0f76d19627bdacdccb89610a58270d97268c4
check_manifest "$projection" PROJECTION.sha256 c5295bfa4bba4d2db1c7563b5a9d424be60bfee30bc3ed09822c4b7971973deb
check_manifest "$ohio" SOURCE.sha256 dc05bb9fae635743fde1ec1db9700dda9e6415257ede7525faa24433d8a3da9d
check_manifest "$ohio_stock" SOURCE.sha256 86f4847af98deca24362edc6006467c1c53e2c7ec88e216f6869f843a5cc78cf
check_manifest "$ohio_formats" SOURCE.sha256 675f869c54cb36e2e8a4555829ed00d8a6d7b8c01065be3a1fcc1633c9c63001
check_manifest "$previous_texas" SOURCE.sha256 46786d7d0ee4ceb5a7a221f0c88f3bee48f9afe06a9becc42c9d8c57158c0caf
check_manifest "$causal_source" SOURCE.sha256 35839764abe16dec55d28b20da261ba7e5f083424794355f50ab8a54a9df6530
check_manifest "$replication_source" SOURCE.sha256 4654186d6f805db6e3a7f279fae48b1b684c7e7967a3eeabba21b1df27dbff86
check_file "$native" 5e00d599ebce5a02c0c017c7323ff08f1a320635f3079af80de0a204160550a4
check_file "$dose/matched_source_dose.py" 243451aef4525868336082ded88eef2a7a4f3df1532b99b714ed5707505a3ec5
check_file "$span/span_exchange.py" 9b9ba2b42524246fb2df1b51de3d894163c01800ac6b272709622f8b53d5991a
check_file "$up/up_exchange.py" 7d982681f013fe6656c06064240b5ea441c8bd38acb48784e5eb9f0ac1975a9c

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$prior_owner:$prior_native:$dose:$span:$up:$replication_source:$causal_source:$previous_texas:$ohio_formats:$ohio_stock:$ohio:$projection:$source"
cd "$stage"
python -BWerror fixture_grade_partition.py >&2
exec python -BWerror grade_partition.py \
    --protocol "$native_stage/PROSPECT.md" --grade-stage-manifest "$stage/SOURCE.sha256" \
    --grade-stage-sha256 "$owner_pin" --native-stage-manifest "$native_stage/SOURCE.sha256" --native-stage-sha256 "$native_stage_pin" \
    --issuance "$issuance" --wire "$wire" --orientation "$source_role/propagation-owner/orientation.private.json" \
    --model-root "$model" --native-helper "$native" --worker-root "$native_stage/results" \
    --prior-grade "$native_stage/prior-grade.safe.json" --prior-worker-root "$prior_propagation/results" \
    --array-job "$array_job" --worker-account "$array_account" "${tasks[@]}" \
    --out "$stage/results/partition-grade-$SLURM_JOB_ID.safe.json"

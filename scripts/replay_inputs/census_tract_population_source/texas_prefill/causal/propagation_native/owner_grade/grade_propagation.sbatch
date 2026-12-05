#!/bin/bash
#SBATCH --job-name=tx-propagation-grade
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH

[[ $# == 13 ]]
wrapper_pin=$1
array_job=$2
array_account=$3
native_stage=$4
shift 4
owner_pin=a10a49899a44da5cdc9364cfe931dc46ed8a03b18f8d86c1c4a74a764a957903
native_stage_pin=a77910fefc6c848a6ba8b9b95c35c953adb27724657c68f1771dd7a292f4df81
protocol=023d105c55c99d89c266ca2f998c2a952d7e3e785b81ee65c6d2c213cfe6fa2b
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
[[ "$stage" == "$base/kam_texas_propagation_owner_grade_v1" && "$native_stage" == "$base"/kam_texas_propagation_native_v1.* ]]
for directory in "$stage" "$stage/logs" "$stage/results" "$native_stage" "$native_stage/results"; do
    owner_directory "$directory"
done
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

check_file "$stage/grade_propagation.sbatch" "$wrapper_pin"
check_manifest "$stage" SOURCE.sha256 "$owner_pin"
check_manifest "$native_stage" SOURCE.sha256 "$native_stage_pin"
check_file "$native_stage/PROSPECT.md" "$protocol"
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
export PYTHONPATH="$prior_native:$dose:$span:$up:$replication_source:$causal_source:$previous_texas:$ohio_formats:$ohio_stock:$ohio:$projection:$source"
cd "$stage"
python -BWerror fixture_grade_propagation.py >&2
exec python -BWerror grade_propagation.py \
    --protocol "$native_stage/PROSPECT.md" --grade-stage-manifest "$stage/SOURCE.sha256" \
    --grade-stage-sha256 "$owner_pin" --native-stage-sha256 "$native_stage_pin" \
    --issuance "$issuance" --wire "$wire" --orientation "$source_role/propagation-owner/orientation.private.json" \
    --model-root "$model" --native-helper "$native" --worker-root "$native_stage/results" \
    --array-job "$array_job" --worker-account "$array_account" "${tasks[@]}" \
    --out "$stage/results/propagation-grade-$SLURM_JOB_ID.safe.json"

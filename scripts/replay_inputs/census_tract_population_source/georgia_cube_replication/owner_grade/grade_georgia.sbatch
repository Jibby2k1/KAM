#!/bin/bash
#SBATCH --job-name=ga-cube-grade
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH

[[ $# == 14 ]] || exit 2
wrapper_pin=$1
owner_pin=$2
array_job=$3
array_account=$4
native_stage=$5
shift 5
prior_owner_pin=2109f06eec7a046bf7f44e2480688935bceb20f0704c50ec1df920571dd236eb
partition_owner_pin=7d95bded0e20619c7c911814755a4616f7c0e7f033f8920ae1075a08588eb7e8
native_stage_pin=b0a882b068f508ddbbfc7e490663fa254798b649d164c97ed01add211556ee86
protocol=c64b47ee2c0bfeb1661c77c1f5b887bbb66ccbdb2e994b4475959485a306ca40
wire_pin=dcd512116cfc44a25b6369dbc9a0f4f348eb47d1c2aa7f0a2440e72117749dce
issuance_pin=d9775fbe38856be4ab4035f4f7f2878ce7645ce1ac42858b991a4d5514bb0a3f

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

is_pin "$wrapper_pin" || exit 2
is_pin "$owner_pin" || exit 2
is_job "$array_job" || exit 2
is_job "${SLURM_JOB_ID:?}" || exit 2
[[ "$array_account" == joel.harley || "$array_account" == uf-dsi ]] || exit 2
[[ "${SLURM_JOB_PARTITION:?}" == hpg-default && "${SLURM_JOB_ACCOUNT:?}" == uf-dsi && -z "${SLURM_JOB_GPUS:-}" ]] || exit 2
[[ "$array_job" != "$SLURM_JOB_ID" ]] || exit 2
tasks=()
raw_jobs=()
for index in 0 1 2; do
    [[ "$1" == "$index" ]] || exit 2
    is_job "$2" || exit 2
    is_pin "$3" || exit 2
    raw_jobs+=("$2")
    tasks+=(--worker "$1" "$2" "$3")
    shift 3
done
[[ "${raw_jobs[0]}" != "${raw_jobs[1]}" && "${raw_jobs[0]}" != "${raw_jobs[2]}" && "${raw_jobs[1]}" != "${raw_jobs[2]}" ]] || exit 2

base=/blue/uf-dsi/$USER
stage=${SLURM_SUBMIT_DIR:?}
[[ "${stage%/*}" == "$base" && "${stage##*/}" =~ ^kam_georgia_cube_owner_grade_v1\.[[:alnum:]]+$ ]] || exit 2
[[ "${native_stage%/*}" == "$base" && "${native_stage##*/}" =~ ^kam_georgia_cube_native_v1\.[[:alnum:]]+$ ]] || exit 2
physical_stage=$(realpath -e -- "$stage") || exit 2
physical_native=$(realpath -e -- "$native_stage") || exit 2
[[ "$physical_stage" == "$stage" && "$physical_native" == "$native_stage" ]] || exit 2
cd -- "$stage"
[[ "$(pwd -P)" == "$stage" ]] || exit 2
for directory in "$stage" "$stage/logs" "$stage/results" "$native_stage" "$native_stage/results"; do
    owner_directory "$directory" || exit 2
done
prior_owner=$base/kam_texas_propagation_owner_grade_v2
partition_owner=$base/kam_texas_partition_owner_grade_v1.bF49MTzq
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
issuance=$native_stage/georgia-worker/issuance.safe.json
wire=$native_stage/georgia-worker/wire.private.json
orientation=$stage/georgia-owner/orientation.private.json

owner_directory "$stage/georgia-owner" || exit 2
owner_directory "$stage/dependencies" || exit 2
check_file "$stage/dependencies/reduce_cube.py" 5df46390d38571aef413768f004f9110adb7e67743523f50cedcbf25db1771c3
check_file "$stage/grade_georgia.sbatch" "$wrapper_pin"
check_manifest "$stage" SOURCE.sha256 "$owner_pin"
check_manifest "$native_stage" SOURCE.sha256 "$native_stage_pin"
check_file "$native_stage/PROSPECT.md" "$protocol"
check_manifest "$prior_owner" SOURCE.sha256 "$prior_owner_pin"
check_manifest "$partition_owner" SOURCE.sha256 "$partition_owner_pin"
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
export PYTHONPATH="$stage/dependencies:$partition_owner:$prior_owner:$prior_native:$dose:$span:$up:$replication_source:$causal_source:$previous_texas:$ohio_formats:$ohio_stock:$ohio:$projection:$source"
python -BWerror fixture_grade_georgia.py >&2
exec python -BWerror grade_georgia.py \
    --grade-stage-manifest "$stage/SOURCE.sha256" --grade-stage-sha256 "$owner_pin" \
    --native-stage-manifest "$native_stage/SOURCE.sha256" --issuance "$issuance" --wire "$wire" \
    --orientation "$orientation" --model-root "$model" --native-helper "$native" \
    --array-job "$array_job" --worker-account "$array_account" "${tasks[@]}" \
    --out "$stage/results/georgia-cube-grade-$SLURM_JOB_ID.safe.json"

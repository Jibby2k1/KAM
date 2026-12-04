#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
[[ $# == 4 ]]
for pin in "$@"; do [[ "$pin" =~ ^[0-9a-f]{64}$ ]]; done
[[ "${SLURM_JOB_PARTITION:?}" == hpg-default && -z "${SLURM_JOB_GPUS:-}" && -z "${SLURM_ARRAY_TASK_ID:-}" ]]
[[ "${SLURM_JOB_ID:?}" =~ ^[1-9][0-9]*$ ]]

base=/blue/uf-dsi/$USER
stage=${SLURM_SUBMIT_DIR:?}
[[ "$stage" == "$base"/kam_texas_propagation_source_v1.* ]]
for directory in "$stage" "$stage/authority" "$stage/results" "$stage/logs"; do
    [[ -d "$directory" && -O "$directory" && ! -L "$directory" && "$(stat -c %a "$directory")" =~ ^(700|2700)$ ]]
done
source=$base/kam_census_tract_population_source_v1
projection=$base/kam_census_tract_population_projection_v2
ohio=$base/kam_census_ohio_role_v1
formats=$base/kam_census_ohio_formats_role_v1
stock_stage=$base/kam_census_texas_prefill_source_v1.49XV0Vzb
causal_stage=$base/kam_census_texas_causal_source_v1.GsJiC8PY
replication_stage=$base/kam_texas_layer8_replication_source_v1.kADo4ndZ
archive=$base/kam_census_tract_population_data_v1
acquisition=$base/kam_census_tract_population_results_v1/acquisition-54242836.private.json
capacity=$base/kam_census_tract_population_projection_results_v2/tract-projected-capacity-54244513.safe.json
stock=$stock_stage/results/texas-prefill-role-54255246
causal=$causal_stage/results/texas-causal-source-54259736
replication=$replication_stage/results/texas-layer8-replication-source-54265381
causal_key=$causal_stage/authority/texas-causal-role.key
replication_key=$replication_stage/authority/replication.key
key=$stage/authority/propagation.key
model=/blue/bala1s/$USER/kam_llama3_factorial_v1
[[ -f "$key" && -O "$key" && ! -L "$key" && "$(stat -c "%a:%s" "$key")" == 600:32 ]]

verify_manifest() {
    local directory=$1 file=$2 pin=$3
    (cd "$directory"
     printf '%s  %s\n' "$pin" "$file" | sha256sum --strict --quiet -c
     sha256sum --strict --quiet -c "$file")
}
cd "$stage"
printf '%s  %s\n' "$2" PROSPECT.md "$3" "$key" "$4" issue_propagation.sbatch \
  91fd308a0b648bb97255aaf4f1f976683c93b685dbacdf778d375f080ea16689 "$acquisition" \
  98fe38accbbb875d705fa4f4d2461269131e7a4a659f3d61fd9ac83492821319 "$capacity" \
  eecb0b2f41534de3bf7ab848167b496892d3c6c0c447cf980d0740289b9625d6 "$stock/issuance.safe.json" \
  dd67805f771d5ad6c423ff8b665906793b70b56c1b4f114a3387e2ba3b934c0a "$causal/issuance.safe.json" \
  240159d9d52c94a86af084c68abe0810d8e7fc156d3536234269f1009080e970 "$replication/issuance.safe.json" \
  | sha256sum --strict --quiet -c
verify_manifest "$stage" SOURCE.sha256 "$1"
verify_manifest "$source" SOURCE.sha256 c5b0c0ace6017c4946f11b127fb0f76d19627bdacdccb89610a58270d97268c4
verify_manifest "$projection" PROJECTION.sha256 c5295bfa4bba4d2db1c7563b5a9d424be60bfee30bc3ed09822c4b7971973deb
verify_manifest "$ohio" SOURCE.sha256 dc05bb9fae635743fde1ec1db9700dda9e6415257ede7525faa24433d8a3da9d
verify_manifest "$formats" SOURCE.sha256 675f869c54cb36e2e8a4555829ed00d8a6d7b8c01065be3a1fcc1633c9c63001
verify_manifest "$stock_stage" SOURCE.sha256 46786d7d0ee4ceb5a7a221f0c88f3bee48f9afe06a9becc42c9d8c57158c0caf
verify_manifest "$causal_stage" SOURCE.sha256 35839764abe16dec55d28b20da261ba7e5f083424794355f50ab8a54a9df6530
verify_manifest "$replication_stage" SOURCE.sha256 4654186d6f805db6e3a7f279fae48b1b684c7e7967a3eeabba21b1df27dbff86

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export PYTHONPATH="$replication_stage:$stock_stage:$causal_stage:$formats:$ohio:$projection:$source"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -BWerror "$stage/fixture_propagation.py" "$model" >&2
exec python -BWerror "$stage/issue_propagation.py" \
 --archive-dir "$archive" --acquisition "$acquisition" --capacity "$capacity" --stock-role "$stock" \
 --causal-role "$causal" --replication-role "$replication" --causal-key "$causal_key" \
 --replication-key "$replication_key" --key "$key" --key-sha256 "$3" \
 --model-root "$model" --protocol "$stage/PROSPECT.md" --protocol-sha256 "$2" \
 --stage-manifest "$stage/SOURCE.sha256" --stage-sha256 "$1" --out "$stage/results" --job "$SLURM_JOB_ID"

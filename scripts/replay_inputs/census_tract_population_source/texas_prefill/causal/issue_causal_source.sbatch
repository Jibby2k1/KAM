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
[[ "$stage" == "$base"/kam_census_texas_causal_source_v1.* ]]
for directory in "$stage" "$stage/authority" "$stage/logs" "$stage/results"; do
    [[ -d "$directory" && -O "$directory" && ! -L "$directory" && "$(stat -c %a "$directory")" =~ ^(700|2700)$ ]]
done
source=$base/kam_census_tract_population_source_v1
projection=$base/kam_census_tract_population_projection_v2
ohio=$base/kam_census_ohio_role_v1
ohio_stock=$base/kam_census_ohio_stock_v2
ohio_formats=$base/kam_census_ohio_formats_role_v1
prior_stage=$base/kam_census_texas_prefill_source_v1.49XV0Vzb
prior_role=$prior_stage/results/texas-prefill-role-54255246
archive_dir=$base/kam_census_tract_population_data_v1
acquisition=$base/kam_census_tract_population_results_v1/acquisition-54242836.private.json
capacity=$base/kam_census_tract_population_projection_results_v2/tract-projected-capacity-54244513.safe.json
model=/blue/bala1s/$USER/kam_llama3_factorial_v1
key=$stage/authority/texas-causal-role.key
[[ -f "$key" && -O "$key" && ! -L "$key" && "$(stat -c '%a:%s' "$key")" == 600:32 ]]

verify_manifest() {
    local path=$1 file=$2 pin=$3
    (cd "$path"
     printf '%s  %s\n' "$pin" "$file" | sha256sum --strict --quiet -c
     sha256sum --strict --quiet -c "$file")
}
cd "$stage"
printf '%s  %s\n' "$2" PROSPECT.md "$3" "$key" "$4" issue_causal_source.sbatch \
  11d2510141e2702ac2ef3ca897cfd336c2ee37d5d2eac1556364af6d23d1f0d2 EXPERIMENT_DESIGN.md \
  91fd308a0b648bb97255aaf4f1f976683c93b685dbacdf778d375f080ea16689 "$acquisition" \
  98fe38accbbb875d705fa4f4d2461269131e7a4a659f3d61fd9ac83492821319 "$capacity" \
  eecb0b2f41534de3bf7ab848167b496892d3c6c0c447cf980d0740289b9625d6 "$prior_role/issuance.safe.json" \
  | sha256sum --strict --quiet -c
verify_manifest "$stage" SOURCE.sha256 "$1"
verify_manifest "$source" SOURCE.sha256 c5b0c0ace6017c4946f11b127fb0f76d19627bdacdccb89610a58270d97268c4
verify_manifest "$projection" PROJECTION.sha256 c5295bfa4bba4d2db1c7563b5a9d424be60bfee30bc3ed09822c4b7971973deb
verify_manifest "$ohio" SOURCE.sha256 dc05bb9fae635743fde1ec1db9700dda9e6415257ede7525faa24433d8a3da9d
verify_manifest "$ohio_stock" SOURCE.sha256 86f4847af98deca24362edc6006467c1c53e2c7ec88e216f6869f843a5cc78cf
verify_manifest "$ohio_formats" SOURCE.sha256 675f869c54cb36e2e8a4555829ed00d8a6d7b8c01065be3a1fcc1633c9c63001
verify_manifest "$prior_stage" SOURCE.sha256 46786d7d0ee4ceb5a7a221f0c88f3bee48f9afe06a9becc42c9d8c57158c0caf

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export PYTHONPATH="$prior_stage:$ohio_formats:$ohio_stock:$ohio:$projection:$source"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -BWerror "$stage/fixture_issue_causal.py" "$model" >&2
exec python -BWerror "$stage/issue_causal_role.py" \
  --archive-dir "$archive_dir" --acquisition "$acquisition" --source-receipt "$capacity" \
  --prior-role "$prior_role" --model-root "$model" --protocol "$stage/PROSPECT.md" \
  --protocol-sha256 "$2" --stage-manifest "$stage/SOURCE.sha256" --stage-sha256 "$1" \
  --key "$key" --key-sha256 "$3" --out "$stage/results" --job "$SLURM_JOB_ID"

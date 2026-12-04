#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH

[[ $# == 5 ]]
for pin in "$@"; do
    [[ "$pin" =~ ^[0-9a-f]{64}$ ]]
done
[[ "$1" == 46786d7d0ee4ceb5a7a221f0c88f3bee48f9afe06a9becc42c9d8c57158c0caf ]]
[[ "$2" == 39d1ec5b640d399251a278b2931db920c52e98d76cb4f84c601af690711a2779 ]]
[[ "$3" == 33ca172f550f063b48b3377db32b6bb0e42b1ea9e5451b29857ce2fdae47720e ]]
[[ "${SLURM_JOB_PARTITION:?}" == hpg-default && -z "${SLURM_JOB_GPUS:-}" ]]
[[ "${SLURM_JOB_ID:?}" =~ ^[1-9][0-9]*$ ]]

base=/blue/uf-dsi/$USER
stage=${SLURM_SUBMIT_DIR:?}
source=$base/kam_census_tract_population_source_v1
projection=$base/kam_census_tract_population_projection_v2
ohio=$base/kam_census_ohio_role_v1
formats=$base/kam_census_ohio_formats_role_v1
acquisition=$base/kam_census_tract_population_results_v1/acquisition-54242836.private.json
capacity=$base/kam_census_tract_population_projection_results_v2/tract-projected-capacity-54244513.safe.json
grade=$base/kam_census_ohio_formats_stock_results_v1/response-grade-54253984.safe.json
model=/blue/bala1s/$USER/kam_llama3_factorial_v1
key=$stage/authority/texas-role.key

[[ "$stage" == "$base"/kam_census_texas_prefill_source_v1.* ]]
for dir in "$stage" "$stage/authority" "$stage/results"; do
    [[ -d "$dir" && -O "$dir" && ! -L "$dir" && "$(stat -c %a "$dir")" == 700 ]]
done
[[ -f "$key" && -O "$key" && ! -L "$key" && "$(stat -c '%a:%s' "$key")" == 600:32 ]]
cd "$stage"
printf '%s  %s\n' "$1" SOURCE.sha256 "$2" PROSPECT.md "$3" HISTORY_AUTHORITY.json "$4" "$key" \
    "$5" issue_texas_prefill.sbatch \
    c5b0c0ace6017c4946f11b127fb0f76d19627bdacdccb89610a58270d97268c4 "$source/SOURCE.sha256" \
    c5295bfa4bba4d2db1c7563b5a9d424be60bfee30bc3ed09822c4b7971973deb "$projection/PROJECTION.sha256" \
    dc05bb9fae635743fde1ec1db9700dda9e6415257ede7525faa24433d8a3da9d "$ohio/SOURCE.sha256" \
    675f869c54cb36e2e8a4555829ed00d8a6d7b8c01065be3a1fcc1633c9c63001 "$formats/SOURCE.sha256" \
    91fd308a0b648bb97255aaf4f1f976683c93b685dbacdf778d375f080ea16689 "$acquisition" \
    98fe38accbbb875d705fa4f4d2461269131e7a4a659f3d61fd9ac83492821319 "$capacity" \
    c6b2b83a923d8760068438b04429ea4841d9e74c0f07b11c2aced02143f77d3d "$grade" \
    | sha256sum --strict --quiet -c
for root in "$stage" "$source" "$ohio" "$formats"; do
    (cd "$root" && sha256sum --strict --quiet -c SOURCE.sha256)
done
(cd "$projection" && sha256sum --strict --quiet -c PROJECTION.sha256)

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export PYTHONPATH="$formats:$ohio:$projection:$source"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -BWerror "$stage/fixture_issue_texas_prefill.py" --model-root "$model" --ohio-grade "$grade" >&2
exec python -BWerror "$stage/issue_texas_prefill.py" \
  --archive-dir "$base/kam_census_tract_population_data_v1" --acquisition "$acquisition" \
  --source-receipt "$capacity" --ohio-grade "$grade" --model-root "$model" \
  --protocol "$stage/PROSPECT.md" --protocol-sha256 "$2" --history "$stage/HISTORY_AUTHORITY.json" --history-sha256 "$3" \
  --stage-manifest "$stage/SOURCE.sha256" --stage-sha256 "$1" --key "$key" --key-sha256 "$4" \
  --out "$stage/results" --job "$SLURM_JOB_ID"

#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH

is_pin() { [[ "$1" =~ ^[0-9a-f]{64}$ ]]; }
is_job() { [[ "$1" =~ ^[1-9][0-9]*$ ]]; }
verify_manifest() {
  local directory=$1 name=$2 pin=$3
  (cd "$directory"
   printf '%s  %s\n' "$pin" "$name" | sha256sum --strict --quiet -c
   sha256sum --strict --quiet -c "$name")
}

[[ $# -ge 4 ]]
phase=$1
stage_pin=$2
protocol_pin=$3
wrapper_pin=$4
shift 4
for pin in "$stage_pin" "$protocol_pin" "$wrapper_pin"; do is_pin "$pin"; done
is_job "${SLURM_JOB_ID:?}"
[[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]
base=/blue/uf-dsi/$USER
stage=${SLURM_SUBMIT_DIR:?}
[[ "$stage" == "$base"/kam_texas_layer8_replication_native_v1.* ]]
for directory in "$stage" "$stage/logs" "$stage/results" "$stage/replication-worker"; do
    [[ -d "$directory" && -O "$directory" && ! -L "$directory" && "$(stat -c %a "$directory")" == 700 ]]
done

source=$base/kam_census_tract_population_source_v1
projection=$base/kam_census_tract_population_projection_v2
ohio=$base/kam_census_ohio_role_v1
ohio_stock=$base/kam_census_ohio_stock_v2
ohio_formats=$base/kam_census_ohio_formats_role_v1
previous_texas=$base/kam_census_texas_prefill_source_v1.49XV0Vzb
causal_source=$base/kam_census_texas_causal_source_v1.GsJiC8PY
replication_source=$base/kam_texas_layer8_replication_source_v1.kADo4ndZ
role=$replication_source/results/texas-layer8-replication-source-54265381
dose=$base/kam_nq_source_matched_dose_v1
span=$base/kam_nq_source_span_transport_v1
up=$base/kam_nq_upstream_native_v1
native=$base/kam_wikisql_singleton_reader_stock_stage_v1/run_stock.py
model=/blue/bala1s/$USER/kam_llama3_factorial_v1
issuance=$stage/replication-worker/issuance.safe.json
wire=$stage/replication-worker/wire.private.json
issuance_pin=240159d9d52c94a86af084c68abe0810d8e7fc156d3536234269f1009080e970
wire_pin=d1ae275c263552f21deb4a300fb500511f9bb5422d341410b39fb28f52e8b082
results=$stage/results
cd "$stage"
printf '%s  %s\n' "$wrapper_pin" layer8_replication.sbatch "$protocol_pin" PROSPECT.md \
  "$issuance_pin" "$issuance" "$wire_pin" "$wire" \
  5e00d599ebce5a02c0c017c7323ff08f1a320635f3079af80de0a204160550a4 "$native" \
  243451aef4525868336082ded88eef2a7a4f3df1532b99b714ed5707505a3ec5 "$dose/matched_source_dose.py" \
  9b9ba2b42524246fb2df1b51de3d894163c01800ac6b272709622f8b53d5991a "$span/span_exchange.py" \
  7d982681f013fe6656c06064240b5ea441c8bd38acb48784e5eb9f0ac1975a9c "$up/up_exchange.py" \
  | sha256sum --strict --quiet -c
verify_manifest "$stage" SOURCE.sha256 "$stage_pin"
[[ -f "$wire" && -O "$wire" && ! -L "$wire" && "$(stat -c %a "$wire")" == 600 ]]

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$dose:$span:$up"
common=(--wire "$wire" --wire-sha256 "$wire_pin" --issuance "$issuance" --issuance-sha256 "$issuance_pin"
        --protocol "$stage/PROSPECT.md" --protocol-sha256 "$protocol_pin"
        --stage-manifest "$stage/SOURCE.sha256" --stage-sha256 "$stage_pin"
        --native-helper "$native" --model-root "$model")

case "$phase" in
  score)
    [[ $# == 0 && "${SLURM_JOB_PARTITION:?}" == hpg-rtx6000 && "${SLURM_JOB_ACCOUNT:?}" != bala1s ]]
    python -BWerror "$stage/fixture_residual.py" "$native" >&2
    exec python -BWerror "$stage/residual_worker.py" "${common[@]}" \
      --output-dir "$results/layer8-native-$SLURM_JOB_ID"
    ;;
  grade)
    [[ $# == 2 && "${SLURM_JOB_PARTITION:?}" == hpg-default && -z "${SLURM_JOB_GPUS:-}" ]]
    score_job=$1
    score_safe_pin=$2
    is_job "$score_job"
    is_pin "$score_safe_pin"
    [[ "$score_job" != "$SLURM_JOB_ID" ]]
    sacct -nPX -j "$score_job" -o JobIDRaw,State,ExitCode,Account,Partition,AllocTRES |
      awk -F'|' -v job="$score_job" '
        $1==job && $2=="COMPLETED" && $3=="0:0" && $4!="" && $4!="bala1s" &&
        $5=="hpg-rtx6000" && $6 ~ /(^|,)gres\/gpu=1(,|$)/ {n++} END {exit(n!=1)}'
    product=$results/layer8-native-$score_job
    printf '%s  %s\n' "$score_safe_pin" "$product/layer8-worker.safe.json" | sha256sum --strict --quiet -c
    verify_manifest "$source" SOURCE.sha256 c5b0c0ace6017c4946f11b127fb0f76d19627bdacdccb89610a58270d97268c4
    verify_manifest "$projection" PROJECTION.sha256 c5295bfa4bba4d2db1c7563b5a9d424be60bfee30bc3ed09822c4b7971973deb
    verify_manifest "$ohio" SOURCE.sha256 dc05bb9fae635743fde1ec1db9700dda9e6415257ede7525faa24433d8a3da9d
    verify_manifest "$ohio_stock" SOURCE.sha256 86f4847af98deca24362edc6006467c1c53e2c7ec88e216f6869f843a5cc78cf
    verify_manifest "$ohio_formats" SOURCE.sha256 675f869c54cb36e2e8a4555829ed00d8a6d7b8c01065be3a1fcc1633c9c63001
    verify_manifest "$previous_texas" SOURCE.sha256 46786d7d0ee4ceb5a7a221f0c88f3bee48f9afe06a9becc42c9d8c57158c0caf
    verify_manifest "$causal_source" SOURCE.sha256 35839764abe16dec55d28b20da261ba7e5f083424794355f50ab8a54a9df6530
    verify_manifest "$replication_source" SOURCE.sha256 4654186d6f805db6e3a7f279fae48b1b684c7e7967a3eeabba21b1df27dbff86
    export PYTHONPATH="$PYTHONPATH:$replication_source:$causal_source:$previous_texas:$ohio_formats:$ohio_stock:$ohio:$projection:$source"
    python -BWerror "$stage/fixture_grade_residual.py" "$native" "$model" >&2
    exec python -BWerror "$stage/grade_residual.py" "${common[@]}" \
      --score-job "$score_job" --worker-receipt-sha256 "$score_safe_pin" --worker-dir "$product" \
      --orientation "$role/replication-owner/orientation.private.json" \
      --out "$results/layer8-grade-$SLURM_JOB_ID.safe.json"
    ;;
  *) exit 64 ;;
esac

#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH

is_pin() { [[ "$1" =~ ^[0-9a-f]{64}$ ]]; }
is_job() { [[ "$1" =~ ^[1-9][0-9]*$ ]]; }
verify_manifest() {
    local directory=$1 filename=$2 pin=$3
    (cd "$directory"
     printf '%s  %s\n' "$pin" "$filename" | sha256sum --strict --quiet -c
     sha256sum --strict --quiet -c "$filename")
}
assert_native_job() {
    sacct -nPX -j "$1" -o JobIDRaw,State,ExitCode,Account,Partition,AllocTRES |
      awk -F'|' -v job="$1" '
        $1==job && $2=="COMPLETED" && $3=="0:0" && $4!="" && $4!="bala1s" &&
        $5=="hpg-rtx6000" && $6 ~ /(^|,)gres\/gpu=1(,|$)/ {n++}
        END { exit(n != 1) }'
}

[[ $# -ge 4 ]]
phase=$1
source_pin=$2
protocol_pin=$3
wrapper_pin=$4
shift 4
for pin in "$source_pin" "$protocol_pin" "$wrapper_pin"; do
    is_pin "$pin"
done
is_job "${SLURM_JOB_ID:?}"
[[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]

base=/blue/uf-dsi/$USER
stage=${SLURM_SUBMIT_DIR:?}
[[ "$stage" == "$base"/kam_census_ohio_readout_geometry_v1.* ]]
for directory in "$stage" "$stage/logs" "$stage/results"; do
    [[ -d "$directory" && -O "$directory" && ! -L "$directory" && "$(stat -c %a "$directory")" =~ ^(700|2700)$ ]]
done
results=$stage/results
source=$base/kam_census_tract_population_source_v1
projection=$base/kam_census_tract_population_projection_v2
old_role_code=$base/kam_census_ohio_role_v1
old_stock_code=$base/kam_census_ohio_stock_v2
format_role_code=$base/kam_census_ohio_formats_role_v1
format_worker_code=$base/kam_census_ohio_formats_stock_v2
format_results=$base/kam_census_ohio_formats_stock_results_v1
format_role=$base/kam_census_ohio_formats_role_results_v1/formats-role-54250738
historical=$format_results/response-stock-54252641
historical_grade=$format_results/response-grade-54253984.safe.json
stock_helper=$old_stock_code/census_ohio_stock.py
native_helper=$base/kam_wikisql_singleton_reader_stock_stage_v1/run_stock.py
format_helper=$format_worker_code/response_stock.py
format_protocol=$format_role_code/NUMERICAL_RESPONSE_PROSPECT.md
model=/blue/bala1s/$USER/kam_llama3_factorial_v1
format_grade_pin=c6b2b83a923d8760068438b04429ea4841d9e74c0f07b11c2aced02143f77d3d
format_issuance_pin=287a731bfd0b241bc30853684571a9b6fa630f230b416849516e65021ce10e53
format_wire_pin=83ec65391d53269ce46f0336921288871ce420ce5da5233aff68a7199a85f872
prior_role=$base/kam_census_ohio_role_results_v1/ohio-role-54247733
prior_grade=$base/kam_census_ohio_stock_results_v2/ohio-stock-grade-54249253.safe.json

cd "$stage"
printf '%s  %s\n' "$wrapper_pin" readout_geometry.sbatch "$protocol_pin" PROSPECT.md \
  "$format_grade_pin" "$historical_grade" "$format_issuance_pin" "$format_role/issuance.safe.json" \
  "$format_wire_pin" "$format_role/worker/wire.private.json" \
  b8abdd3b9818ce18b88376fa2633bfd7282f0c52cf4e0e50000cdae577d5e22b "$format_protocol" \
  73c0de3b7d21f8cfe21331e8fd17698f70a10d68888c199bdf15fb436b6df3b4 "$stock_helper" \
  5e00d599ebce5a02c0c017c7323ff08f1a320635f3079af80de0a204160550a4 "$native_helper" \
  8698005fc9f524b87f30207105240c83b16c66bd806545d00f7d3c1b217ff4f0 "$format_helper" | sha256sum --strict --quiet -c
verify_manifest "$stage" SOURCE.sha256 "$source_pin"
verify_manifest "$source" SOURCE.sha256 c5b0c0ace6017c4946f11b127fb0f76d19627bdacdccb89610a58270d97268c4
verify_manifest "$projection" PROJECTION.sha256 c5295bfa4bba4d2db1c7563b5a9d424be60bfee30bc3ed09822c4b7971973deb
verify_manifest "$old_role_code" SOURCE.sha256 dc05bb9fae635743fde1ec1db9700dda9e6415257ede7525faa24433d8a3da9d
verify_manifest "$old_stock_code" SOURCE.sha256 86f4847af98deca24362edc6006467c1c53e2c7ec88e216f6869f843a5cc78cf
verify_manifest "$format_role_code" SOURCE.sha256 675f869c54cb36e2e8a4555829ed00d8a6d7b8c01065be3a1fcc1633c9c63001
verify_manifest "$format_worker_code" SOURCE.sha256 93ab562900d02e46354ee61106bf6271e9211d610754c01c106226aaa2996b31

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export PYTHONPATH="$format_worker_code:$format_role_code:$old_stock_code:$old_role_code:$projection:$source"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
common=(--protocol "$stage/PROSPECT.md" --protocol-sha256 "$protocol_pin"
        --stage-manifest "$stage/SOURCE.sha256" --stage-sha256 "$source_pin"
        --response-helper "$format_helper" --stock-helper "$stock_helper"
        --native-helper "$native_helper" --old-protocol "$format_protocol" --old-grade "$historical_grade")

case "$phase" in
  score)
    [[ $# == 0 && "${SLURM_JOB_PARTITION:?}" == hpg-rtx6000 && "${SLURM_JOB_ACCOUNT:?}" != bala1s ]]
    python -BWerror "$stage/fixture_readout_geometry.py" "$stock_helper" "$native_helper" >&2
    exec python -BWerror "$stage/readout_worker.py" "${common[@]}" \
      --wire "$format_role/worker/wire.private.json" --wire-sha256 "$format_wire_pin" \
      --issuance "$format_role/issuance.safe.json" --issuance-sha256 "$format_issuance_pin" \
      --old-grade-sha256 "$format_grade_pin" --model-root "$model" \
      --output-dir "$results/readout-native-$SLURM_JOB_ID"
    ;;
  grade)
    [[ $# == 2 && "${SLURM_JOB_PARTITION:?}" == hpg-default && -z "${SLURM_JOB_GPUS:-}" ]]
    worker_job=$1
    worker_pin=$2
    is_job "$worker_job"
    is_pin "$worker_pin"
    [[ "$worker_job" != 54252641 && "$worker_job" != "$SLURM_JOB_ID" ]]
    assert_native_job "$worker_job"
    assert_native_job 54252641
    worker_out=$results/readout-native-$worker_job
    printf '%s  %s\n' "$worker_pin" "$worker_out/readout-geometry-worker.safe.json" \
      ed21c7706dd8d837285489716f01d7135ffa2c6d8e02b1fa1aaac21c29d92ba1 "$historical/response-worker.safe.json" \
      555fb5cd67228ef8b09602a95886b1427e53c9ed431e72bb8befa10b38a12741 "$historical/response-scores.private.json" \
      0c6e7f14e516e5d70957490e8108b5f69070ac2657bfd478f68fd019a8199d92 "$prior_role/issuance.safe.json" \
      aae97d84356be484c727ac5603b754b7c01b80279fec1c852946f650fd85f36e "$prior_grade" | sha256sum --strict --quiet -c
    exec python -BWerror "$stage/grade_readout.py" "${common[@]}" --role-dir "$format_role" \
      --worker-dir "$worker_out" --worker-job "$worker_job" --worker-receipt-sha256 "$worker_pin" \
      --old-worker-dir "$historical" --old-role-stage-manifest "$format_role_code/SOURCE.sha256" \
      --old-worker-stage-manifest "$format_worker_code/SOURCE.sha256" --prior-issuance "$prior_role/issuance.safe.json" \
      --prior-grade "$prior_grade" --prior-orientation "$prior_role/owner/orientation.private.json" \
      --out "$results/readout-geometry-grade-$SLURM_JOB_ID.safe.json"
    ;;
  *) exit 64 ;;
esac

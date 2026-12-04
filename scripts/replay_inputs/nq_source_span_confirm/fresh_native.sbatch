#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE

[[ $# -ge 8 && "$2" =~ ^[a-f0-9]{64}$ ]]
phase=$1
stage_pin=$2
source_job=$3
source_pin=$4
engineering_material_job=$5
engineering_material_pin=$6
confirmation_material_job=$7
confirmation_material_pin=$8
shift 8
for id in "$source_job" "$engineering_material_job" "$confirmation_material_job"; do
  [[ "$id" =~ ^[1-9][0-9]*$ ]]
done
for pin in "$source_pin" "$engineering_material_pin" "$confirmation_material_pin"; do
  [[ "$pin" =~ ^[a-f0-9]{64}$ ]]
done

stage=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
old=/blue/bala1s/$USER
stock=$base/kam_nq_upstream_native_v1
span=$base/kam_nq_source_span_transport_v1
legacy_grade=$base/kam_nq_source_span_grade_v1
owner=$base/kam_nq_source_span_confirm_source_v1
prospect=$base/kam_nq_publisher_train_hf_v1/hf/HF_TRAIN_SOURCE_PROSPECT.md
protocol=$stage/PROTOCOL.md
source=$owner/sealed-$source_job/source-capacity.safe.json
engineering=$owner/engineering-materialization-$engineering_material_job
confirmation=$owner/confirmation-materialization-$confirmation_material_job
stock_pin=c9ca2ec6a7776df2390e0eeca3abe625faf60149b5edd4c3eab53f7728943db8
stock_owner=3e4ec371b2f2133d766938c3ff80b450ab439c76d1746ee2c08c9142b669e68b
span_pin=1823e22074c037b2a0dc0b6bdde616d1af8dfbe570ba409b0c6b28b97215e491
legacy_grade_pin=c94c349212110305d02e002bfb50a89b7fbbb569067ff67f70e2e9c341937ac4
runtime_pin=9b7411f2fddfd5b0af893684d74a67eae67813e5388c434aae33f30f2aac1246
prospect_pin=afa07f0a00b3b4c5cbceddccab3ef62c2f5a25aa3fcc863e0d9c7c9ef9f1fc68
protocol_pin=c9386aba4adb9624bb73463c9a2fef30c5b73341438530c6db5af6502d943b98

cd "$stage"
printf '%s  %s\n' "$stage_pin" SOURCE.sha256 "$stock_pin" "$stock/SOURCE.sha256" \
  "$stock_owner" "$stock/score/OWNER.sha256" "$runtime_pin" "$stock/ARCHIVED_NATIVE.sha256" \
  "$span_pin" "$span/SOURCE.sha256" "$legacy_grade_pin" "$legacy_grade/SOURCE.sha256" "$prospect_pin" "$prospect" "$protocol_pin" "$protocol" \
  "$source_pin" "$source" "$engineering_material_pin" "$engineering/materialization.safe.json" \
  "$confirmation_material_pin" "$confirmation/materialization.safe.json" | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
(cd "$stock" && sha256sum --strict --quiet -c SOURCE.sha256 && sha256sum --strict --quiet -c ARCHIVED_NATIVE.sha256)
(cd "$stock/score" && sha256sum --strict --quiet -c OWNER.sha256)
(cd "$span" && sha256sum --strict --quiet -c SOURCE.sha256)
(cd "$legacy_grade" && sha256sum --strict --quiet -c SOURCE.sha256)

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export PYTHONPATH="$stage:$span:$legacy_grade:$stock:$stock/score:$stock/archived-native/scripts:$stock/archived-native"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

shared=(--stage "$stock" --output-root "$stage" --protocol "$protocol" --source-protocol "$prospect"
  --source-receipt "$source" --source-receipt-sha256 "$source_pin" --engineering-dir "$engineering"
  --engineering-materialization-sha256 "$engineering_material_pin" --confirmation-dir "$confirmation"
  --confirmation-materialization-sha256 "$confirmation_material_pin" --fit-authority "$stock/fit-authority.json"
  --runtime-source-sha256 "$stock_pin")
seeds=(731201 731211 731221)
arms=(top4-linear top4-silu)
ages=(64 256)

read_gate() {
  local job=$1 pin=$2
  [[ "$job" =~ ^[1-9][0-9]*$ && "$pin" =~ ^[a-f0-9]{64}$ ]]
  gate=(--engineering-roster "$stage/engineering-roster-$job.safe.json" --engineering-roster-sha256 "$pin")
}

check_receipt() {
  local job=$1
  [[ "$job" =~ ^[1-9][0-9]*$ ]]
  sacct -X -n -P -j "$job" -o JobIDRaw,State,ExitCode,Account,Partition,AllocTRES |
    awk -F '|' -v id="$job" '$1 == id && $2 == "COMPLETED" && $3 == "0:0" && $4 != "bala1s" && $5 == "hpg-rtx6000" && $6 ~ /(^|,)gres\/gpu=1(,|$)/ {n++} END {if (n != 1) exit 65}'
}

case "$phase" in
  engineering|confirmation)
    index=${SLURM_ARRAY_TASK_ID:?}
    [[ "$index" =~ ^([0-9]|1[01])$ ]]
    gate=()
    if [[ "$phase" == confirmation ]]; then
      [[ $# == 2 ]]
      read_gate "$1" "$2"
    else
      [[ $# == 0 ]]
    fi
    exec python -B "$stage/run_fresh_span.py" "${shared[@]}" "${gate[@]}" \
      --root "$old/kam_llama3_factorial_v1" --work "$old/kam_live_token_factorial_nov28_v1" \
      --seed "${seeds[index/4]}" --arm "${arms[(index/2)%2]}" --age "${ages[index%2]}" --phase "$phase"
    ;;
  gate|grade)
    gate=()
    states=()
    if [[ "$phase" == grade ]]; then
      [[ $# == 50 ]]
      read_gate "$1" "$2"
      shift 2
    else
      [[ $# == 24 ]]
    fi
    for seed in "${seeds[@]}"; do
      for arm in "${arms[@]}"; do
        for age in "${ages[@]}"; do
          [[ "$1" =~ ^[a-f0-9]{64}$ ]]
          check_receipt "$2"
          states+=(--state "$seed" "$arm" "$age" "$1" "$2")
          shift 2
          if [[ "$phase" == grade ]]; then
            [[ "$1" =~ ^[a-f0-9]{64}$ ]]
            check_receipt "$2"
            states+=("$1" "$2")
            shift 2
          fi
        done
      done
    done
    python -B -W error "$stage/fixture_fresh_span.py"
    if [[ "$phase" == gate ]]; then
      exec python -B "$stage/seal_engineering.py" "${shared[@]}" "${states[@]}" \
        --out "$stage/engineering-roster-$SLURM_JOB_ID.safe.json"
    fi
    exec python -B "$stage/reduce_fresh_span.py" "${shared[@]}" "${gate[@]}" "${states[@]}" \
      --out "$stage/confirmation-result-$SLURM_JOB_ID.safe.json"
    ;;
  *) exit 64 ;;
esac

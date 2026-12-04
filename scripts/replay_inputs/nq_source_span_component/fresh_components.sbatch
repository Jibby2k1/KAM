#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE

is_job() { [[ "$1" =~ ^[1-9][0-9]*$ ]]; }
is_pin() { [[ "$1" =~ ^[a-f0-9]{64}$ ]]; }

[[ $# -ge 8 ]]
phase=$1
stage_pin=$2
fresh_result_job=$3
fresh_result_pin=$4
source_job=$5
engineering_material_job=$6
confirmation_material_job=$7
previous_gate_job=$8
shift 8
is_pin "$stage_pin" && is_pin "$fresh_result_pin" || exit 64
for job in "$fresh_result_job" "$source_job" "$engineering_material_job" "$confirmation_material_job" "$previous_gate_job"; do
  is_job "$job" || exit 64
done

stage=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
old=/blue/bala1s/$USER
stock=$base/kam_nq_upstream_native_v1
span=$base/kam_nq_source_span_transport_v1
legacy_grade=$base/kam_nq_source_span_grade_v1
owner=$base/kam_nq_source_span_confirm_source_v1
previous=$base/kam_nq_source_span_confirm_native_v2
source_prospect=$base/kam_nq_publisher_train_hf_v1/hf/HF_TRAIN_SOURCE_PROSPECT.md
component_prospect=$stage/PROSPECT.md
fresh_protocol=$previous/PROTOCOL.md
fresh_result=$previous/confirmation-result-$fresh_result_job.safe.json
source=$owner/sealed-$source_job/source-capacity.safe.json
engineering=$owner/engineering-materialization-$engineering_material_job
confirmation=$owner/confirmation-materialization-$confirmation_material_job
previous_gate=$previous/engineering-roster-$previous_gate_job.safe.json
branch=$stage/branch-$fresh_result_job.safe.json

cd "$stage"
printf '%s  %s\n' "$stage_pin" SOURCE.sha256 \
  "$fresh_result_pin" "$fresh_result" \
  7051c19547a0347515943f655486806ac26a247722dfd46915f75cfa5604c42b "$previous/SOURCE.sha256" \
  c9ca2ec6a7776df2390e0eeca3abe625faf60149b5edd4c3eab53f7728943db8 "$stock/SOURCE.sha256" \
  3e4ec371b2f2133d766938c3ff80b450ab439c76d1746ee2c08c9142b669e68b "$stock/score/OWNER.sha256" \
  9b7411f2fddfd5b0af893684d74a67eae67813e5388c434aae33f30f2aac1246 "$stock/ARCHIVED_NATIVE.sha256" \
  1823e22074c037b2a0dc0b6bdde616d1af8dfbe570ba409b0c6b28b97215e491 "$span/SOURCE.sha256" \
  c94c349212110305d02e002bfb50a89b7fbbb569067ff67f70e2e9c341937ac4 "$legacy_grade/SOURCE.sha256" \
  afa07f0a00b3b4c5cbceddccab3ef62c2f5a25aa3fcc863e0d9c7c9ef9f1fc68 "$source_prospect" \
  c9386aba4adb9624bb73463c9a2fef30c5b73341438530c6db5af6502d943b98 "$fresh_protocol" \
  64b02d185a7d265ec707961c7d3f5d7768257c7c90a707322c166817c7dfeb97 "$stage/cube_hooks.py" \
  a90fc36bef51b5dccfc6394166e95cd0a56637ff4f7671357b8f91addf31f1aa "$component_prospect" |
  sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
(cd "$previous" && sha256sum --strict --quiet -c SOURCE.sha256)
(cd "$stock" && sha256sum --strict --quiet -c SOURCE.sha256 && sha256sum --strict --quiet -c ARCHIVED_NATIVE.sha256)
(cd "$stock/score" && sha256sum --strict --quiet -c OWNER.sha256)
(cd "$span" && sha256sum --strict --quiet -c SOURCE.sha256)
(cd "$legacy_grade" && sha256sum --strict --quiet -c SOURCE.sha256)

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export PYTHONPATH="$stage:$previous:$span:$legacy_grade:$stock:$stock/score:$stock/archived-native/scripts:$stock/archived-native"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

accounted_seconds() {
  local job=$1 partition=$2 gpu=$3 state=$4
  is_job "$job" || return 64
  sacct -X -n -P -j "$job" -o JobIDRaw,State,ExitCode,Account,Partition,AllocTRES,ElapsedRaw,TimelimitRaw |
    awk -F '|' -v id="$job" -v partition="$partition" -v one_gpu="$gpu" -v state="$state" '
      $1 == id && $2 == state && $3 == "0:0" && $4 != "" && $4 != "bala1s" && $5 == partition {
        if (one_gpu) acceptable = ($6 ~ /(^|,)gres\/gpu=1(,|$)/)
        else acceptable = ($6 !~ /(^|,)gres\/gpu=/)
        if (state == "COMPLETED" && $7 ~ /^[0-9]+$/) seconds = $7
        else if (state == "RUNNING" && $8 ~ /^[1-9][0-9]*$/) seconds = 60*$8
        else seconds = -1
        if (acceptable && (seconds > 0 || (seconds == 0 && !one_gpu))) {n++; result = seconds}
      }
      END {if (n != 1) exit 65; print result}'
}

admit_wall() {
  local observed=$1 budget=$2 minimum=$((6*$1 + 300))
  [[ "$budget" -ge "$minimum" ]] || {
    printf 'Confirmation wall-time admission failed (%ss required, %ss allocated)\n' "$minimum" "$budget" >&2
    return 65
  }
  printf 'Wall-time admission: %ss engineering, %ss required, %ss allocated\n' "$observed" "$minimum" "$budget"
}

running_wall_seconds() {
  local job=$1
  accounted_seconds "$job" hpg-rtx6000 1 RUNNING && return
  sleep 2
  accounted_seconds "$job" hpg-rtx6000 1 RUNNING && return
  sleep 2
  accounted_seconds "$job" hpg-rtx6000 1 RUNNING
}

if [[ "$phase" == branch ]]; then
  [[ $# == 0 ]]
  accounted_seconds "$fresh_result_job" hpg-default 0 COMPLETED >/dev/null
  exec python -B "$stage/seal_component_branch.py" --prospect "$component_prospect" --fresh-result "$fresh_result" \
    --fresh-result-sha256 "$fresh_result_pin" --out "$branch"
fi

[[ $# -ge 1 ]]
branch_pin=$1
shift
is_pin "$branch_pin" || exit 64
printf '%s  %s\n' "$branch_pin" "$branch" | sha256sum --strict --quiet -c
common=(--stage "$stock" --component-stage "$stage" --component-source-sha256 "$stage_pin"
  --output-root "$stage" --branch "$branch" --branch-sha256 "$branch_pin"
  --component-prospect "$component_prospect" --fresh-result "$fresh_result" --fresh-protocol "$fresh_protocol"
  --source-protocol "$source_prospect" --source-receipt "$source" --fit-authority "$stock/fit-authority.json"
  --engineering-dir "$engineering")
runtime=(--root "$old/kam_llama3_factorial_v1" --work "$old/kam_live_token_factorial_nov28_v1")
prior=(--confirmation-dir "$confirmation" --previous-native-root "$previous" --previous-engineering-roster "$previous_gate")
seeds=(731201 731211 731221)
arms=(top4-linear top4-silu)
ages=(64 256)

read_gate() {
  local job=$1 pin=$2
  is_pin "$pin" || return 64
  accounted_seconds "$job" hpg-default 0 COMPLETED >/dev/null
  gate_path=$stage/component-engineering-gate-$job.safe.json
  printf '%s  %s\n' "$pin" "$gate_path" | sha256sum --strict --quiet -c
  gate=(--new-engineering-gate "$gate_path" --new-engineering-gate-sha256 "$pin")
}

case "$phase" in
  engineering|confirmation)
    index=${SLURM_ARRAY_TASK_ID:?}
    [[ "$index" =~ ^([0-9]|1[01])$ ]]
    seed=${seeds[index/4]}
    arm=${arms[(index/2)%2]}
    age=${ages[index%2]}
    requested=(--phase "$phase" --seed "$seed" --arm "$arm" --age "$age")
    if [[ "$phase" == engineering ]]; then
      [[ $# == 0 ]]
      exec python -B "$stage/run_fresh_components.py" "${common[@]}" "${runtime[@]}" "${requested[@]}"
    fi
    [[ $# == 2 ]]
    read_gate "$1" "$2"
    engineering_job=$(python -B -c 'import json, sys
with open(sys.argv[1], encoding="utf-8") as stream:
    print(json.load(stream)["engineering_receipts"][sys.argv[2]]["job_id"])' "$gate_path" "$seed-$arm-$age")
    engineering_seconds=$(accounted_seconds "$engineering_job" hpg-rtx6000 1 COMPLETED)
    confirmation_limit=$(running_wall_seconds "$SLURM_JOB_ID")
    admit_wall "$engineering_seconds" "$confirmation_limit"
    exec python -B "$stage/run_fresh_components.py" "${common[@]}" "${runtime[@]}" "${prior[@]}" "${gate[@]}" \
      "${requested[@]}"
    ;;
  gate|grade)
    fields=5
    if [[ "$phase" == grade ]]; then
      [[ $# -ge 2 ]]
      read_gate "$1" "$2"
      shift 2
      fields=6
    else
      [[ $# -ge 1 && "$1" =~ ^[1-9][0-9]{2,4}$ ]]
      planned_wall=$1
      shift
    fi
    [[ $# == $((3*fields)) || $# == $((6*fields)) || $# == $((12*fields)) ]]
    states=()
    while [[ $# -gt 0 ]]; do
      is_pin "$4" || exit 64
      state_seconds=$(accounted_seconds "$5" hpg-rtx6000 1 COMPLETED)
      if [[ "$phase" == gate ]]; then
        admit_wall "$state_seconds" "$planned_wall"
        states+=(--gate-state "$1" "$2" "$3" "$4" "$5")
      else
        is_pin "$6" || exit 64
        states+=(--state "$1" "$2" "$3" "$4" "$5" "$6")
      fi
      shift "$fields"
    done
    if [[ "$phase" == gate ]]; then
      exec python -B "$stage/run_fresh_components.py" "${common[@]}" "${states[@]}" --phase seal-engineering \
        --gate-out "$stage/component-engineering-gate-$SLURM_JOB_ID.safe.json"
    fi
    exec python -B "$stage/reduce_fresh_components.py" "${common[@]}" "${prior[@]}" "${gate[@]}" "${states[@]}" \
      --out "$stage/component-confirmation-result-$SLURM_JOB_ID.safe.json"
    ;;
  *) exit 64 ;;
esac

#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE

is_job() { [[ "$1" =~ ^[1-9][0-9]*$ ]]; }
is_pin() { [[ "$1" =~ ^[a-f0-9]{64}$ ]]; }

[[ $# -ge 8 ]]
phase=$1
stage_sha=$2
fresh_result_job=$3
fresh_result_sha=$4
source_job=$5
engineering_material_job=$6
confirmation_material_job=$7
fitted_gate_job=$8
shift 8

is_pin "$stage_sha" && is_pin "$fresh_result_sha" || exit 64
for id in "$fresh_result_job" "$source_job" "$engineering_material_job" "$confirmation_material_job" "$fitted_gate_job"; do
  is_job "$id" || exit 64
done

stage=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
old=/blue/bala1s/$USER
stock=$base/kam_nq_upstream_native_v1
span=$base/kam_nq_source_span_transport_v1
older_grade=$base/kam_nq_source_span_grade_v1
owner=$base/kam_nq_source_span_confirm_source_v1
previous=$base/kam_nq_source_span_confirm_native_v2
source_prospect=$base/kam_nq_publisher_train_hf_v1/hf/HF_TRAIN_SOURCE_PROSPECT.md
source=$owner/sealed-$source_job/source-capacity.safe.json
engineering=$owner/engineering-materialization-$engineering_material_job
confirmation=$owner/confirmation-materialization-$confirmation_material_job
result=$previous/confirmation-result-$fresh_result_job.safe.json
fitted_gate=$previous/engineering-roster-$fitted_gate_job.safe.json

cd "$stage"
printf '%s  %s\n' "$stage_sha" SOURCE.sha256 "$fresh_result_sha" "$result" \
  7051c19547a0347515943f655486806ac26a247722dfd46915f75cfa5604c42b "$previous/SOURCE.sha256" \
  c9ca2ec6a7776df2390e0eeca3abe625faf60149b5edd4c3eab53f7728943db8 "$stock/SOURCE.sha256" \
  3e4ec371b2f2133d766938c3ff80b450ab439c76d1746ee2c08c9142b669e68b "$stock/score/OWNER.sha256" \
  9b7411f2fddfd5b0af893684d74a67eae67813e5388c434aae33f30f2aac1246 "$stock/ARCHIVED_NATIVE.sha256" \
  1823e22074c037b2a0dc0b6bdde616d1af8dfbe570ba409b0c6b28b97215e491 "$span/SOURCE.sha256" \
  c94c349212110305d02e002bfb50a89b7fbbb569067ff67f70e2e9c341937ac4 "$older_grade/SOURCE.sha256" \
  64b02d185a7d265ec707961c7d3f5d7768257c7c90a707322c166817c7dfeb97 "$stage/cube_hooks.py" \
  9a80f759d0a664e5479bffd6eff9f1e7ec1a9b53c1f640df760ab8c2c62418b9 "$stage/seal_component_branch.py" \
  9655474e9273f15b265e17c6d11175d576dbf6cc8a8d797a1d27ddf841469cce "$stage/component_statistics.py" \
  e4dc35e12f49a6a1ac674ed0382c1a2ab8cceca9348272914d848a7c9a50d9c4 "$stage/PROSPECT.md" |
  sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
(cd "$previous" && sha256sum --strict --quiet -c SOURCE.sha256)
(cd "$stock" && sha256sum --strict --quiet -c SOURCE.sha256 && sha256sum --strict --quiet -c ARCHIVED_NATIVE.sha256)
(cd "$stock/score" && sha256sum --strict --quiet -c OWNER.sha256)
(cd "$span" && sha256sum --strict --quiet -c SOURCE.sha256)
(cd "$older_grade" && sha256sum --strict --quiet -c SOURCE.sha256)

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export PYTHONPATH="$stage:$previous:$span:$older_grade:$stock:$stock/score:$stock/archived-native/scripts:$stock/archived-native"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

completed() {
  local job=$1 partition=$2 gpu=$3
  is_job "$job" || return 64
  sacct -X -n -P -j "$job" -o JobIDRaw,State,ExitCode,Account,Partition,AllocTRES |
    awk -F '|' -v id="$job" -v expected="$partition" -v gpu="$gpu" '
      $1 == id && $2 == "COMPLETED" && $3 == "0:0" && $4 != "" && $4 != "bala1s" && $5 == expected {
        one = ($6 ~ /(^|,)gres\/gpu=1(,|$)/); any = ($6 ~ /(^|,)gres\/gpu=/)
        if ((gpu && one) || (!gpu && !any)) count++
      }
      END {if (count != 1) exit 65}'
}

completed "$fresh_result_job" hpg-default 0
common=(--base-stage "$stage" --base-source-sha256 "$stage_sha" --output-root "$stage"
  --runtime-stage "$stock" --prospect "$stage/PROSPECT.md" --protocol "$previous/PROTOCOL.md"
  --source-protocol "$source_prospect" --fresh-result "$result" --fresh-result-sha256 "$fresh_result_sha"
  --source-receipt "$source" --fit-authority "$stock/fit-authority.json" --engineering-dir "$engineering"
  --model-root "$old/kam_llama3_factorial_v1" --training-root "$old/kam_live_token_factorial_nov28_v1")

case "$phase" in
  engineering)
    [[ $# == 0 ]]
    exec python -B "$stage/run_base_span.py" "${common[@]}" --phase engineering
    ;;
  confirmation|grade)
    [[ $# -ge 2 ]]
    is_pin "$2" || exit 64
    completed "$1" hpg-rtx6000 1
    common+=(--phase confirmation --confirmation-dir "$confirmation" --engineering-job-id "$1" --engineering-sha256 "$2")
    shift 2
    if [[ "$phase" == confirmation ]]; then
      [[ $# == 0 ]]
      exec python -B "$stage/run_base_span.py" "${common[@]}"
    fi
    [[ $# == 2 ]]
    is_pin "$2" || exit 64
    completed "$1" hpg-rtx6000 1
    completed "$fitted_gate_job" hpg-default 0
    exec python -B "$stage/reduce_base_span.py" "${common[@]}" --base-job-id "$1" --base-receipt-sha256 "$2" \
      --fitted-root "$previous" --fitted-engineering-roster "$fitted_gate" \
      --out "$stage/base-span-result-$SLURM_JOB_ID.safe.json"
    ;;
  *) exit 64 ;;
esac

#!/bin/bash
#SBATCH --job-name=nq-rms-upstream-cuts
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
is_pin() { [[ "$1" =~ ^[a-f0-9]{64}$ ]]; }
is_job() { [[ "$1" =~ ^[1-9][0-9]*$ ]]; }

[[ $# -ge 3 ]]
mode=$1
upstream_pin=$2
upstream_protocol=$3
rms_pin=7115be80aa0d857a5bf2ed4b34f1e708ff03a97747d239de1c939d73f9ba30ab
rms_protocol=a65ec63edd9a2a046d80bd8ab5aae797b25620ca8bc7d4b74687e5ab7dd56e83
secant_pin=866d80bbd0c6769503c3cb13f24b99613c86592649c91ed338254b7d60a0b534
secant_protocol=bd9f2dabb74d2487af1040cbece38bf6801b4fad6af8cee8007890e71bba9624
replay_pin=0956baa441644bd968511de21735754bb52a4b8db3e383d0aa4157d9f091515e
direction_pin=d1193f329abc36251bb373d72a2bde790689bbf3909f15e46be9923bec083738
metric_pin=6eddb596a3ccd1cd279b86bdc67ac475ccde4fff38115e6276b016c508b4c1dc
recipient_pin=0f399155990d0bceeacad524fa4873deb6fcb4c0b5fba86412f2e8dba4ec3920
prospect=cde534de94b001b7449e6545300bf8eaf036cec8231f428babca51f448961d3e
dose_pin=c47612bf934a27ce429ab213e92e2116f667ecb9d000f58a85a6a76db38d4f57
shift 3
is_pin "$upstream_pin" && is_pin "$upstream_protocol"
is_job "${SLURM_JOB_ID:?}"
case "$mode" in
  score|grade) phase=$mode ;;
  *) exit 64 ;;
esac

upstream=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
rms=$base/kam_nq_final_rms_bend_v1
[[ "$upstream" == "$base/kam_nq_rms_upstream_cuts_v1" && -d "$upstream" && -O "$upstream" && ! -L "$upstream" ]]
(cd "$upstream" && printf '%s  %s\n' "$upstream_pin" SOURCE.sha256 "$upstream_protocol" PROSPECT.md |
 sha256sum --strict --quiet -c && sha256sum --strict --quiet -c SOURCE.sha256)
secant=$base/kam_nq_stored_fp32_secants_v1
[[ "$rms" == "$base/kam_nq_final_rms_bend_v1" && -d "$rms" && -O "$rms" && ! -L "$rms" ]]
(cd "$rms" && printf '%s  %s\n' "$rms_pin" SOURCE.sha256 "$rms_protocol" PROSPECT.md |
 sha256sum --strict --quiet -c && sha256sum --strict --quiet -c SOURCE.sha256)
replay=$base/kam_nq_value_direction_stored_replay_v2
[[ "$secant" == "$base/kam_nq_stored_fp32_secants_v1" && -d "$secant" && -O "$secant" && ! -L "$secant" ]]
(cd "$secant" && printf '%s  %s\n' "$secant_pin" SOURCE.sha256 "$secant_protocol" PROSPECT.md |
 sha256sum --strict --quiet -c && sha256sum --strict --quiet -c SOURCE.sha256)
direction=$base/kam_nq_value_direction_engineering_v1
[[ "$replay" == "$base/kam_nq_value_direction_stored_replay_v2" && -d "$replay" && -O "$replay" && ! -L "$replay" ]]
(cd "$replay" && printf '%s  %s\n' "$replay_pin" SOURCE.sha256 |
 sha256sum --strict --quiet -c && sha256sum --strict --quiet -c SOURCE.sha256)
metric=$base/kam_nq_frozen_suffix_reader_metric_v1
[[ "$direction" == "$base/kam_nq_value_direction_engineering_v1" && -d "$direction" && -O "$direction" && ! -L "$direction" ]]
(cd "$direction" && printf '%s  %s\n' "$direction_pin" SOURCE.sha256 |
 sha256sum --strict --quiet -c && sha256sum --strict --quiet -c SOURCE.sha256)
recipient=$base/kam_nq_untouched_recipient_age_v1
cross=$base/kam_nq_cross_checkpoint_geometry_v1
cross_pin=2b324d895212b6c226a6836b2b17ee31b21be2e36290dbc3a6842c309644d105
dose=$base/kam_nq_matched_dose_behavior_development_v1
archive=/blue/bala1s/$USER
component=$base/kam_nq_source_span_component_focal_v2
component_pin=b41ad65431e98ebcc7c01411457f8f6b0ba7721362c5d198831f7ff5b93c1263
previous=$base/kam_nq_source_span_confirm_native_v2
owner=$base/kam_nq_source_span_confirm_source_v1
stock=$base/kam_nq_upstream_native_v1
span=$base/kam_nq_source_span_transport_v1
legacy_grade=$base/kam_nq_source_span_grade_v1
branch=$component/branch-54165225.safe.json
crossed=$component/component-confirmation-result-54174704.safe.json
source_prospect=$base/kam_nq_publisher_train_hf_v1/hf/HF_TRAIN_SOURCE_PROSPECT.md
source=$owner/sealed-54151946/source-capacity.safe.json
engineering=$owner/engineering-materialization-54160040
legacy_dose=$base/kam_nq_source_matched_dose_v1
legacy_root=$base/kam_nq_source_matched_dose_results_v1
prior_dose=$legacy_root/dose-engineering-54179009.safe.json
blend=$base/kam_nq_source_matched_dose_blend_v1
blend_results=$base/kam_nq_source_matched_dose_blend_results_v1
blend_grade=$blend_results/blend-engineering-54181063.safe.json
outputs=$base/kam_nq_matched_dose_behavior_results_v1

[[ "$metric" == "$base/kam_nq_frozen_suffix_reader_metric_v1" && -d "$metric" && -O "$metric" && ! -L "$metric" ]]
(cd "$metric" && printf '%s  %s\n' "$metric_pin" SOURCE.sha256 "$prospect" PROSPECT.md |
 sha256sum --strict --quiet -c && sha256sum --strict --quiet -c SOURCE.sha256)
[[ "$recipient" == "$base/kam_nq_untouched_recipient_age_v1" && -d "$recipient" && -O "$recipient" && ! -L "$recipient" ]]
(cd "$recipient" && printf '%s  SOURCE.sha256\n' "$recipient_pin" | sha256sum --strict --quiet -c && sha256sum --strict --quiet -c SOURCE.sha256)
[[ "$cross" == "$base/kam_nq_cross_checkpoint_geometry_v1" && -d "$cross" && -O "$cross" && ! -L "$cross" ]]
(cd "$cross" && printf '%s  SOURCE.sha256\n' "$cross_pin" | sha256sum --strict --quiet -c && sha256sum --strict --quiet -c SOURCE.sha256)
[[ "${SLURM_JOB_ACCOUNT:?}" != bala1s ]]
cd "$dose"
printf '%s  %s\n' "$dose_pin" SOURCE.sha256 \
  f7346eaa1121be2c44dda14b996a77ddf58022c08cae6cd80affebda8868e2dd "$dose/PROTOCOL.md" \
  7b4aa271ea0334b145300c245d3a772a8c3874b6978126eda35667ee5545bfdf "$blend/SOURCE.sha256" \
  5b8d5ff027b652d23b6cef19ce48ef092a14789acdeed262e74b15f849c334a6 "$blend_grade" \
  5d1c2fbbd60482dc120c52a1080787eae013b9e2f3cdaaba239eecb2f33593f9 "$blend/PROTOCOL.md" \
  41642a5d5fa6cedd1cf43d114d4a4090fa185d1a19b503213a1bdff2315244d1 "$legacy_dose/PROTOCOL.md" \
  c6808f5ef45db3165b0a009e41f8faef3a5829bd8f0fda619a6268b0695c94ac "$legacy_dose/SOURCE.sha256" \
  f52ee970e49deaa0638e98820d45c3a3ec16c1a8cd22da5975fa9a1a05104581 "$prior_dose" \
  "$component_pin" "$component/SOURCE.sha256" \
  7051c19547a0347515943f655486806ac26a247722dfd46915f75cfa5604c42b "$previous/SOURCE.sha256" \
  c9ca2ec6a7776df2390e0eeca3abe625faf60149b5edd4c3eab53f7728943db8 "$stock/SOURCE.sha256" \
  3e4ec371b2f2133d766938c3ff80b450ab439c76d1746ee2c08c9142b669e68b "$stock/score/OWNER.sha256" \
  9b7411f2fddfd5b0af893684d74a67eae67813e5388c434aae33f30f2aac1246 "$stock/ARCHIVED_NATIVE.sha256" \
  1823e22074c037b2a0dc0b6bdde616d1af8dfbe570ba409b0c6b28b97215e491 "$span/SOURCE.sha256" \
  c94c349212110305d02e002bfb50a89b7fbbb569067ff67f70e2e9c341937ac4 "$legacy_grade/SOURCE.sha256" \
  73921a3badf5c316480c08930a9011a661c5b6f6e3dd2375f2108a1933aca97d "$branch" \
  812816c563c8aa5073065ab31638759f6741886254c166584dc1f17f045e3261 "$source" \
  5ffb65178de9b49927c1e3f5c89a99538c91d299f5ae5628888841f18bb8616d "$engineering/materialization.safe.json" \
  df861528b8b3947a9b558e1244d24a01bd9a3b9578d9e044a8a4e80cf986c98a "$crossed" |
  sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
for dir in "$blend" "$legacy_dose" "$component" "$previous" "$stock" "$span" "$legacy_grade"; do
  (cd "$dir" && sha256sum --strict --quiet -c SOURCE.sha256)
done
(cd "$stock" && sha256sum --strict --quiet -c ARCHIVED_NATIVE.sha256)
(cd "$stock/score" && sha256sum --strict --quiet -c OWNER.sha256)

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export KAM_NQ_READER_METRIC_STAGE="$metric" KAM_NQ_READER_METRIC_STAGE_SHA256="$metric_pin"
export KAM_NQ_READER_METRIC_PROSPECT_SHA256="$prospect" KAM_NQ_READER_METRIC_PHASE="$mode"
export KAM_NQ_RECIPIENT_CROSS_RESULTS="$base/kam_nq_cross_checkpoint_geometry_results_v1"
export KAM_NQ_READER_METRIC_AGE_OUTPUT="$base/kam_nq_untouched_recipient_age_results_v1"
export KAM_NQ_READER_METRIC_OUTPUT="$base/kam_nq_frozen_suffix_reader_metric_results_v1"
export KAM_NQ_VALUE_DIRECTION_STAGE="$direction" KAM_NQ_VALUE_DIRECTION_STAGE_SHA256="$direction_pin"
export KAM_NQ_VALUE_DIRECTION_PROSPECT_SHA256=$(sha256sum "$direction/PROSPECT.md" | cut -d' ' -f1)
export KAM_NQ_VALUE_DIRECTION_OUTPUT="$base/kam_nq_value_direction_engineering_results_v1"
export KAM_NQ_VALUE_DIRECTION_PHASE="$mode"
export KAM_NQ_VALUE_REPLAY_STAGE="$replay" KAM_NQ_VALUE_REPLAY_STAGE_SHA256="$replay_pin"
export KAM_NQ_VALUE_REPLAY_OUTPUT="$base/kam_nq_value_direction_stored_replay_results_v2"
export KAM_NQ_VALUE_REPLAY_AMENDMENT_SHA256=$(sha256sum "$replay/AMENDMENT.md" | cut -d' ' -f1)
export KAM_NQ_SECANT_STAGE="$secant" KAM_NQ_SECANT_OUTPUT="$base/kam_nq_stored_fp32_secants_results_v1"
export KAM_NQ_SECANT_STAGE_SHA256="$secant_pin" KAM_NQ_SECANT_PROSPECT_SHA256="$secant_protocol"
export KAM_NQ_RMS_STAGE="$rms" KAM_NQ_RMS_OUTPUT="$base/kam_nq_final_rms_bend_results_v1"
export KAM_NQ_RMS_STAGE_SHA256="$rms_pin" KAM_NQ_RMS_PROSPECT_SHA256="$rms_protocol"
export KAM_NQ_RMS_UPSTREAM_STAGE="$upstream" KAM_NQ_RMS_UPSTREAM_OUTPUT="$base/kam_nq_rms_upstream_cuts_results_v1"
export KAM_NQ_RMS_UPSTREAM_STAGE_SHA256="$upstream_pin" KAM_NQ_RMS_UPSTREAM_PROSPECT_SHA256="$upstream_protocol"
export PYTHONPATH="$upstream:$rms:$secant:$replay:$direction:$metric:$recipient:$cross:$dose:$blend:$legacy_dose:$component:$previous:$span:$legacy_grade:$stock:$stock/score:$stock/archived-native/scripts:$stock/archived-native"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

common=(--stage "$stock" --component-stage "$component" --component-source-sha256 "$component_pin"
  --output-root "$outputs" --branch "$branch" --branch-sha256 73921a3badf5c316480c08930a9011a661c5b6f6e3dd2375f2108a1933aca97d
  --component-prospect "$component/PROSPECT.md" --fresh-result "$previous/confirmation-result-54165225.safe.json"
  --fresh-protocol "$previous/PROTOCOL.md" --source-protocol "$source_prospect" --source-receipt "$source"
  --fit-authority "$stock/fit-authority.json" --engineering-dir "$engineering"
  --root "$archive/kam_llama3_factorial_v1" --work "$archive/kam_live_token_factorial_nov28_v1"
  --protocol "$legacy_dose/PROTOCOL.md" --blend-protocol "$blend/PROTOCOL.md" --legacy-root "$legacy_root"
  --behavior-protocol "$dose/PROTOCOL.md" --blend-result "$blend_grade" --blend-root "$blend_results"
  --prior-dose-grade "$prior_dose" --component-grade "$crossed" --dose-stage-sha256 "$dose_pin"
  --job-id "$SLURM_JOB_ID" --phase "$phase")

case "$phase" in
  score)
    [[ $# == 0 && "${SLURM_JOB_PARTITION:?}" == hpg-rtx6000 ]]
    index=$SLURM_ARRAY_TASK_ID
    [[ "$index" =~ ^[012]$ ]]
    seeds=(731201 731211 731221)
    exec python -B "$upstream/run_upstream_cuts.py" "${common[@]}" --seed "${seeds[index]}"
    ;;
  grade)
    [[ $# == 12 && "${SLURM_JOB_PARTITION:?}" == hpg-default && -z "${SLURM_JOB_GPUS:-}" ]]
    states=()
    while [[ $# -gt 0 ]]; do
      [[ "$1" =~ ^7312(01|11|21)$ ]]
      is_job "$2" && is_pin "$3" && is_pin "$4"
      sacct -X -n -P -j "$2" -o JobIDRaw,State,ExitCode,Account,Partition,AllocTRES |
        awk -F '|' -v job="$2" '
          $1==job && $2=="COMPLETED" && $3=="0:0" && $4!="" && $4!="bala1s" && $5=="hpg-rtx6000" &&
          $6 ~ /(^|,)gres\/gpu=1(,|$)/ { n++ } END { exit(n != 1) }'
      states+=(--state "$1" "$2" "$3" "$4")
      shift 4
    done
    exec python -B "$upstream/run_upstream_cuts.py" "${common[@]}" "${states[@]}"
    ;;
  *) exit 64 ;;
esac

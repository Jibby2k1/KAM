#!/bin/bash
set -euo pipefail
umask 077
[[ $# -ge 2 && "$2" =~ ^[a-f0-9]{64}$ ]]
phase=$1
stage_sha=$2
shift 2
stage=${SLURM_SUBMIT_DIR:?}
job=${SLURM_JOB_ID:?}
base=/blue/uf-dsi/$USER
protocol=47178925125d7128fe29da303469ec3634e1fa4090ab91cdd4228c913206decc
[[ "$job" =~ ^[1-9][0-9]*$ && ${SLURM_JOB_PARTITION:?} == hpg-default && ${SLURM_JOB_ACCOUNT:?} == uf-dsi ]]
[[ -z ${SLURM_JOB_GPUS:-} && ${SLURM_GPUS_ON_NODE:-0} == 0 ]]
[[ -d "$stage" && ! -L "$stage" && -O "$stage" && $(stat -c '%a' "$stage") == 700 ]]
cd "$stage"
printf '%s  %s\n' "$stage_sha" SOURCE.sha256 "$protocol" PROSPECT.md | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256

completed_cpu() {
    local id=$1
    [[ "$id" =~ ^[1-9][0-9]*$ ]]
    sacct -X -n -P -j "$id" -o JobIDRaw,State,ExitCode,Account,Partition,AllocTRES |
        awk -F '|' -v id="$id" '$1 == id && $2 == "COMPLETED" && $3 == "0:0" && $4 == "uf-dsi" &&
          $5 == "hpg-default" && $6 !~ /(^|,)gres\/gpu=/ {count++} END {if (count != 1) exit 65}'
}

pinned() {
    local file=$1 known=$2
    [[ "$known" =~ ^[a-f0-9]{64}$ && -f "$file" && ! -L "$file" && -O "$file" && $(stat -c '%a' "$file") == 600 ]]
    printf '%s  %s\n' "$known" "$file" | sha256sum --strict --quiet -c
}

source "$base/venvs/kam/bin/activate"
unset PYTHONHOME PYTHONOPTIMIZE
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$stage:$stage/authority"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

common=(--authority "$stage/authority" --protocol "$stage/PROSPECT.md" --protocol-sha256 "$protocol")
hotpot=(--source hotpot --projection "$base/kam_hotpot_neighbor_recurrence_v1/projection-54144643"
  --native-tapes "$base/kam_hotpot_forward_native_development_v1"
  --hotpot-inputs "/blue/bala1s/$USER/kam_live_token_factorial_nov28_v1/inputs.json"
  --hotpot-canary "$base/kam_hotpot_forward_native_canary_v1/forward-geometry-canary-731201.safe.json"
  --hotpot-fit-authority "$base/kam_nq_upstream_native_v1/fit-authority.json"
  --hotpot-span-replicas "$base/kam_hotpot_forward_development_spans_v1/run-1/development-spans"
                          "$base/kam_hotpot_forward_development_spans_v1/run-2/development-spans"
  --hotpot-null-replicas "$base/kam_hotpot_forward_development_null_v1/run-1/development-null"
                          "$base/kam_hotpot_forward_development_null_v1/run-2/development-null"
  --hotpot-null-calibration "$stage/authority/development-null-calibration.safe.json")
twowiki=(--source twowiki --projection "$base/kam_twowiki_neighbor_replication_v1/projection-54146615"
  --native-tapes "$base/kam_twowiki_native_score_v1"
  --twowiki-handoff-replicas "$base/kam_twowiki_native_panel_seal_v1/run-1" "$base/kam_twowiki_native_panel_seal_v1/run-2"
  --twowiki-execution "$stage/authority/2wiki-native-owner-execution.safe.json")
release="$stage/$phase-$job"

case "$phase" in
    development)
        [[ $# == 0 ]]
        completed_cpu 54144643
        mkdir -m 700 "$release"
        chmod g-s "$release"
        feature_sha=$(python -B -W error issue_lead_block.py "${common[@]}" "${hotpot[@]}" --phase features --out "$release/features.private.npz")
        printf 'development_features_sha256=%s\n' "$feature_sha"
        target_sha=$(python -B -W error issue_lead_block.py "${common[@]}" "${hotpot[@]}" --phase targets \
            --feature-block "$release/features.private.npz" "$feature_sha" --out "$release/targets.private.npz")
        printf 'development_targets_sha256=%s\n' "$target_sha"
        ;;
    held-features)
        [[ $# == 0 ]]
        completed_cpu 54146615
        mkdir -m 700 "$release"
        chmod g-s "$release"
        feature_sha=$(python -B -W error issue_lead_block.py "${common[@]}" "${twowiki[@]}" --phase features --out "$release/features.private.npz")
        printf 'held_features_sha256=%s\n' "$feature_sha"
        ;;
    fit)
        [[ $# == 5 && "$1" != "$4" ]]
        completed_cpu "$1"
        completed_cpu "$4"
        dev="$stage/development-$1"
        held="$stage/held-features-$4"
        pinned "$dev/features.private.npz" "$2"
        pinned "$dev/targets.private.npz" "$3"
        pinned "$held/features.private.npz" "$5"
        mkdir -m 700 "$release"
        chmod g-s "$release"
        exec python -B -W error locked_prediction.py fit --stage-manifest-sha256 "$stage_sha" \
            --development-features "$dev/features.private.npz" "$2" --development-targets "$dev/targets.private.npz" "$3" \
            --held-features "$held/features.private.npz" "$5" --model "$release/model.private.npz" \
            --prediction "$release/prediction.private.npz" --receipt "$release/prediction-lock.private.json"
        ;;
    held-targets)
        [[ $# == 4 && "$1" != "$3" ]]
        completed_cpu "$1"
        completed_cpu "$3"
        held="$stage/held-features-$1"
        fit="$stage/fit-$3"
        pinned "$held/features.private.npz" "$2"
        pinned "$fit/prediction-lock.private.json" "$4"
        mkdir -m 700 "$release"
        chmod g-s "$release"
        target_sha=$(python -B -W error issue_lead_block.py "${common[@]}" "${twowiki[@]}" --phase targets \
            --feature-block "$held/features.private.npz" "$2" --prediction-lock "$fit/prediction-lock.private.json" "$4" \
            --frozen-prediction "$fit/prediction.private.npz" --stage-manifest-sha256 "$stage_sha" \
            --fitted-model "$fit/model.private.npz" --out "$release/targets.private.npz")
        printf 'held_targets_sha256=%s\n' "$target_sha"
        ;;
    grade)
        [[ $# == 6 && "$1" != "$3" && "$1" != "$5" && "$3" != "$5" ]]
        completed_cpu "$1"
        completed_cpu "$3"
        completed_cpu "$5"
        held="$stage/held-features-$1"
        fit="$stage/fit-$3"
        targets="$stage/held-targets-$5"
        pinned "$held/features.private.npz" "$2"
        pinned "$fit/prediction-lock.private.json" "$4"
        pinned "$targets/targets.private.npz" "$6"
        mkdir -m 700 "$release"
        chmod g-s "$release"
        exec python -B -W error locked_prediction.py grade --stage-manifest-sha256 "$stage_sha" \
            --held-features "$held/features.private.npz" "$2" --lock "$fit/prediction-lock.private.json" "$4" \
            --prediction "$fit/prediction.private.npz" --model "$fit/model.private.npz" \
            --held-targets "$targets/targets.private.npz" "$6" --output "$release/profile-stability-behavior.safe.json"
        ;;
    *) exit 64 ;;
esac

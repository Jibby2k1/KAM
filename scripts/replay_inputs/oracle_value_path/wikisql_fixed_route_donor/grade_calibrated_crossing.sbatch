#!/usr/bin/env bash
set -euo pipefail
umask 077

fail() {
    printf '%s\n' "$1" >&2
    exit 1
}

if [[ $# != 3 && $# != 4 ]]; then
    echo 'Usage: grade_calibrated_crossing.sbatch ARCHIVED_EFFECT_STAGE CROSSING_PACKAGE EXPECTED_PACKAGE_SHA [FIDELITY_REDUCER_DIR]' >&2
    exit 2
fi
stage=$1
package=$2
package_sha=$3
fidelity_reducer_dir=${4:-}
worker_array=54101200
canary_job=54101199
manifest_sha=adbed07c1165a1981b54c512f94dc757fb330a26d7eb1d2fd9946e9797ab46c0
[[ "$package_sha" =~ ^[0-9a-f]{64}$ ]] || fail 'Use the independently committed crossing package SHA-256.'
for folder in "$stage" "$package"; do
    [[ -d "$folder" && ! -L "$folder" && $(stat -c %u:%a "$folder") == "$(id -u):700" ]] \
        || fail 'The archive and separate crossing package must be owner-only directories.'
done
package=$(cd -- "$package" && pwd -P)
cd -- "$stage"
stage=$(pwd -P)
[[ "$package/" != "$stage/"* ]] || fail 'The diagnostic package must be outside the archived effect stage.'
(
    cd -- "$package"
    files=(reduce_calibrated_donor_effect.py reduce_calibrated_donor_crossing.py CROSSING_PROTOCOL.md calibrated-donor-effect.safe.json)
    for name in CROSSING.SHA256 "${files[@]}"; do
        [[ -f "$name" && ! -L "$name" && $(stat -c %u:%a "$name") == "$(id -u):600" ]] \
            || fail 'A crossing package member is not an owner-only regular file.'
    done
    [[ $(sha256sum CROSSING.SHA256 | cut -d ' ' -f1) == "$package_sha" ]] \
        || fail 'The crossing package SHA-256 changed.'
    sha256sum "${files[@]}" | cmp -s CROSSING.SHA256 - || fail 'The crossing package source seal changed.'
)
sha256sum -c --quiet SOURCE.sha256 CALIBRATED.sha256 EFFECT.sha256 OWNER.sha256 || fail 'The calibrated effect stage seal changed.'

manifest=calibrated-effect-tapes.sha256
canary=calibrated-donor-effect-canary-731201.safe.json
workers=(calibrated-donor-effect-731201.private.json calibrated-donor-effect-731211.private.json
         calibrated-donor-effect-731221.private.json)
for name in "$manifest" "${workers[@]}" "$canary"; do
    [[ -f "$name" && ! -L "$name" && $(stat -c %u:%a "$name") == "$(id -u):600" ]] \
        || fail 'Expected an owner-only manifest or score receipt.'
done

scratch=$(mktemp -d "$package/.grade-calibrated-crossing.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
cp -- "$manifest" "$scratch/committed.sha256"
[[ $(sha256sum "$scratch/committed.sha256" | cut -d ' ' -f1) == "$manifest_sha" ]] || fail 'Worker manifest digest changed.'
sha256sum "${workers[@]}" "$canary" > "$scratch/actual.sha256"
cmp -s "$scratch/committed.sha256" "$scratch/actual.sha256" || fail 'Calibrated worker or canary digest changed.'
head -n 3 "$scratch/committed.sha256" > "$scratch/workers.sha256"
workers_sha=$(sha256sum "$scratch/workers.sha256" | cut -d ' ' -f1)
canary_sha=$(tail -n 1 "$scratch/committed.sha256" | cut -d ' ' -f1)

runtime=/blue/uf-dsi/$USER
band=$runtime/kam_wikisql_layer_band_dev_v1
geometry=$runtime/kam_wikisql_band_source_specificity_v2
residual=$runtime/kam_wikisql_residual_patch_v1
original=$runtime/kam_wikisql_fixed_route_donor_v1
for reference in "$band" "$geometry" "$residual" "$original"; do
    (cd "$reference" && sha256sum -c --quiet SOURCE.sha256) || fail 'A prior source stage seal changed.'
done
(cd "$band" && sha256sum -c --quiet GRADER.sha256) || fail 'The frozen band grader seal changed.'

jobs=()
completed=0
accounting=$(sacct --allocations --noheader --parsable2 -j "$worker_array" -o JobIDRaw,JobID,Account,State,ExitCode)
while IFS='|' read -r raw logical account state code; do
    if [[ "$logical" =~ ^${worker_array}_([0-2])$ ]]; then
        index=${BASH_REMATCH[1]}
        [[ "$raw" =~ ^[1-9][0-9]*$ && "$account" == uf-sps && "$state" == COMPLETED && "$code" == 0:0 ]] \
          || fail 'A calibrated array task lacks successful UF-SPS accounting.'
        [[ -z ${jobs[index]+defined} && "$raw" != "$canary_job" ]] || fail 'A calibrated array task is duplicated.'
        jobs[index]=$raw
        ((completed += 1))
    fi
done <<< "$accounting"
[[ "$completed" == 3 && "${jobs[0]}" != "${jobs[1]}" && "${jobs[0]}" != "${jobs[2]}" && "${jobs[1]}" != "${jobs[2]}" ]] \
  || fail 'The complete three-fit array accounting is required.'

canary_completed=0
accounting=$(sacct --allocations --noheader --parsable2 -j "$canary_job" -o JobIDRaw,JobID,Account,State,ExitCode)
while IFS='|' read -r raw logical account state code; do
    if [[ "$logical" == "$canary_job" ]]; then
        [[ "$raw" == "$canary_job" && "$account" == uf-dsi && "$state" == COMPLETED && "$code" == 0:0 ]] \
          || fail 'The calibrated canary lacks successful UF-DSI accounting.'
        ((canary_completed += 1))
    fi
done <<< "$accounting"
[[ "$canary_completed" == 1 ]] || fail 'Exactly one completed calibrated canary is required.'

[[ "${jobs[*]}" == '54110261 54110566 54101200' ]] || fail 'The archived fixed-fit scheduler IDs changed.'

archived_code=$stage/code/wikisql_fixed_route_donor
fidelity_reducer_dir=${fidelity_reducer_dir:-$archived_code}
original_code=$original/code/wikisql_fixed_route_donor
printf '%s  %s\n' \
    a5da25592e85aecb8f92896becd8cb227d3975e99edfc04957a63d8e344012e9 "$fidelity_reducer_dir/reduce_calibrated_fidelity.py" \
    5ca3b7df81ea6594a54aa7bb39c11e7087af4448012ff44d226038611a218acb "$original_code/reduce_donor_exchange.py" \
    1cbf6e8baf0c6c80c3ff9af534329b756136ec3dbe8858a5bb389b6ae9f7e910 "$original_code/reduce_donor_metrics.py" \
    | sha256sum -c --quiet || fail 'A required pinned donor grading module differs.'
export PYTHONPATH="$package:$fidelity_reducer_dir:$original_code:$geometry/code/wikisql_band_source_specificity:$band"
module load pytorch/2.8.0
source "$runtime/venvs/kam/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$package/calibrated-donor-crossing.safe.json
python -B "$package/reduce_calibrated_donor_crossing.py" \
  --stage "$stage" --tape-manifest "$scratch/workers.sha256" --tape-manifest-sha256 "$workers_sha" \
  --geometry-stage "$geometry/geometry" \
  --geometry-manifest-sha256 4eaef35d5a7f9e58d333c2d6bed7111e8a1409009abacdda47ba38ff7ebe8c8e \
  --overlay-stage "$original/overlay" \
  --overlay-manifest-sha256 4e2b10316d56d761df2d166a5753057d2eda7d89fbdd6e687df13b91698f79aa \
  --layout-stage "$residual" --archived-band-stage "$band" --protocol "$archived_code/PROTOCOL.md" \
  --effect-protocol "$archived_code/CALIBRATED_EFFECT_PROTOCOL.md" --dose-fidelity-receipt "$stage/calibrated-fidelity.safe.json" \
  --development-receipt "$geometry/layer-band-development.safe.json" --edge-development-receipt "$band/edge-bundle.safe.json" \
  --held-band-receipt "$stage/held-band-confirmation.safe.json" --canary "$stage/$canary" --canary-sha256 "$canary_sha" \
  --canary-job-id "$canary_job" --job-ids "${jobs[@]}" \
  --crossing-protocol "$package/CROSSING_PROTOCOL.md" \
  --published-effect-receipt "$package/calibrated-donor-effect.safe.json" --out "$out"
sha256sum "$out"

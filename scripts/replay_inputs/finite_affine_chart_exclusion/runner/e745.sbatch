#!/usr/bin/env bash
set -euo pipefail
umask 077
base=/blue/uf-dsi/rvalle1
r="$base/kam_e745_finite_chart_exclusion_20261203_v1"
train="$base/kam_e716_learned_score_text_20261203_v2"
wiki="$base/kam_e720_wikitext_project_held_20261203_v1"
prior="$base/kam_e729_affine_write_shadow_20261203_v1"
route="$base/kam_e735_native_route_membership_20261203_v1"
finite="$base/kam_e739_finite_affine_write_shadow_20261203_v1"
stage="$r/stage-v2"
role=$1
p=$2
case "$role" in
  TinyStories) tag=tiny ;;
  WikiText) tag=wiki ;;
  *) exit 2 ;;
esac
verify() {
    cd "$1"
    printf '%s  %s\n' "$2" "$3" | sha256sum -c --quiet
    sha256sum -c --quiet "$3"
}
verify "$stage" "$p" E745_STAGE.sha256
verify "$wiki/master-v1" a353f69343304f28a5655625520bc9a31a098b7309dd0538e85d32716ecd668e E720_STAGE.sha256
verify "$prior/stage-v1" 0ffe36b28fef11f1bb3a61d29422ad22f6d6c114fbe0dcb2e0e72b9048b5e2c7 E729_STAGE.sha256
verify "$route/stage-v1" 67f6581be4330f06b194799c26a501f82b0c53f4aa5615f8332b0deab96083ba E735_STAGE.sha256
verify "$finite/stage-v1" 449a43478dc1a5210daa757fcb3c619ffe4a0104d41b6d0da8fdba8af07844df E739_STAGE.sha256
source "$train/stage-v1/driver/runtime_e716.sh" "$train" 2542f87a0ab15fe5e10f7047159a4f3764bb84a4baec3b623dfd13354bfd63ba
export PYTHONPATH="$stage/runner:$stage/numeric:$finite/stage-v1/runner:$finite/stage-v1/physical:$finite/stage-v1/numeric:$prior/stage-v1/physical:$route/stage-v1/runner:$route/stage-v1/grader:$wiki/master-v1/grading:$wiki/master-v1/source:$PYTHONPATH"
exec python -B "$stage/runner/run_e745.py" --role "$role" --stage-sha256 "$p" \
  --archive "$e716_archive" --output "$r/$tag/assessment.safe.json"

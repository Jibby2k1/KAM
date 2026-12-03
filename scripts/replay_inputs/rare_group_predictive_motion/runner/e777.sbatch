#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=18G
#SBATCH --time=00:35:00
#SBATCH --job-name=kam-e777-predictive-motion
set -euo pipefail
umask 077
base=/blue/uf-dsi/rvalle1
source_role="$base/kam_e743_wikitext_geometry_replication_20261203_v1"
operator="$base/kam_e753_native_score_operator_20261203_v1"
r="$base/kam_e777_rare_group_predictive_20261203_v1"
train="$base/kam_e716_learned_score_text_20261203_v2"
wiki="$base/kam_e720_wikitext_project_held_20261203_v1"
prior="$base/kam_e729_affine_write_shadow_20261203_v1"
route="$base/kam_e735_native_route_membership_20261203_v1"
finite="$base/kam_e739_finite_affine_write_shadow_20261203_v1"
stage="$r/stage-v1"
group="$base/kam_e769_rare_group_mechanism_20261203_v1"
pin=$1
qual=$2
worker=$3
verify() {
  cd "$1"
  printf '%s  %s\n' "$2" "$3" | sha256sum -c --quiet
  sha256sum -c --quiet "$3"
}
verify "$stage" "$pin" E777_STAGE.sha256
verify "$group/stage-v1" 0ba3f9320eb45335d0f64f3801b944d601c037217bc3064c116757f909a4d398 E769_STAGE.sha256
verify "$operator/stage-v1" 73203df51c2a7c7ff199a5de2756c7b0ecfa3fdfedbb277241a35e204ad7287e E753_STAGE.sha256
verify "$source_role/stage-v1" 23bb6f9ff900fb72afcf7a66dedb5fb67ce5b7a8c097aaaa03b7f9790bbf8590 E743_SOURCE.sha256
verify "$wiki/master-v1" a353f69343304f28a5655625520bc9a31a098b7309dd0538e85d32716ecd668e E720_STAGE.sha256
verify "$prior/stage-v1" 0ffe36b28fef11f1bb3a61d29422ad22f6d6c114fbe0dcb2e0e72b9048b5e2c7 E729_STAGE.sha256
verify "$route/stage-v1" 67f6581be4330f06b194799c26a501f82b0c53f4aa5615f8332b0deab96083ba E735_STAGE.sha256
verify "$finite/stage-v1" 449a43478dc1a5210daa757fcb3c619ffe4a0104d41b6d0da8fdba8af07844df E739_STAGE.sha256
source "$train/stage-v1/driver/runtime_e716.sh" "$train" 2542f87a0ab15fe5e10f7047159a4f3764bb84a4baec3b623dfd13354bfd63ba
export PYTHONPATH="$group/stage-v1/runner:$operator/stage-v1/runner:$operator/stage-v1/numeric:$route/stage-v1/physical:$source_role/stage-v1:$finite/stage-v1/runner:$finite/stage-v1/physical:$finite/stage-v1/numeric:$prior/stage-v1/physical:$route/stage-v1/runner:$route/stage-v1/grader:$wiki/master-v1/grading:$PYTHONPATH"
exec python -B "$stage/runner/run_e777.py" --archive "$e716_archive" --stage-sha256 "$pin" \
  --worker "$source_role/qualified-v1/worker" --worker-sha256 "$worker" --qualification-sha256 "$qual" \
  --output "$r/result-v1/assessment.safe.json"

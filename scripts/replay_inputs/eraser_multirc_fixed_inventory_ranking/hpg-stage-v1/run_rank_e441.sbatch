#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:15:00
set -euo pipefail
umask 077
root=$1
lane=$2
pin=efb609e4a5fce5ae270e2d31fcd740113fe19f1f3b8d07cd15a5cb73117f262c
handoff=3017dbee290329e60013ff55b79408cadc3f6a886968289e71a828537d995417
hash() { sha256sum "$1" | cut -d' ' -f1; }
cd "$root/source-v1"
printf '%s  E441_STAGE.sha256\n' "$pin" | sha256sum -c --quiet
sha256sum -c --quiet E441_STAGE.sha256
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
role_args=()
append_role() {
  role=$1
  prefix=$2
  dir="$root/compute-v1/roles/$role"
  role_args+=("--$prefix-tokens" "$dir/tokens" "--$prefix-token-sha256" "$(hash "$dir/tokens/token-receipt.safe.json")")
  role_args+=("--$prefix-features" "$dir/features" "--$prefix-encoding-sha256" "$(hash "$dir/features/encoding.safe.json")")
  role_args+=("--$prefix-lexical" "$dir/lexical" "--$prefix-lexical-sha256" "$(hash "$dir/lexical/lexical-receipt.safe.json")")
  if test "$role" = fit || test "$role" = tuning; then role_args+=("--$prefix-labels" "$dir/support"); fi
}
common=(--stage-sha256 "$pin" --handoff "$root/compute-v1/handoff.safe.json" --handoff-sha256 "$handoff" --device cuda)
selected="$root/selection-v1"
case "$lane" in
 fit)
  append_role fit fit
  append_role tuning tuning
  exec python -B rank_stage_e441.py fit "${common[@]}" --output "$selected" "${role_args[@]}"
  ;;
 rank)
  chosen=$(hash "$selected/selection.safe.json")
  for held in official-development official-test; do
   role_args=()
   append_role "$held" target
   python -B rank_stage_e441.py rank "${common[@]}" --role "$held" --output "$root/rank-$held-v1" \
      --selection "$selected" --selection-sha256 "$chosen" "${role_args[@]}"
  done
  ;;
 *) exit 2 ;;
esac

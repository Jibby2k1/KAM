#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:25:00
set -euo pipefail
umask 077
root=$1
lane=$2
pin=25e9f262f45721fd2a7e6180bdd3eddcec686e407645723ef0268fca285eb2b8
handoff=667b8f230e404156c07ab741b2664c3709737e951c5025dc2d2585418169c0e8
hash() { sha256sum "$1" | cut -d' ' -f1; }
cd "$root/source-v1"
printf '%s  E451_STAGE.sha256\n' "$pin" | sha256sum -c --quiet
sha256sum -c --quiet E451_STAGE.sha256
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
common=(--e450-stage-sha256 4015af5045de2eee8d79b2be8f65030baeb723e2aa1dab1aeab5f2141c7095f1 --stage-sha256 "$pin" --handoff "$root/compute-v1/handoff.safe.json" --handoff-sha256 "$handoff" --device cuda)
selected="$root/selection-v1"
case "$lane" in
 fit)
  append_role fit fit
  append_role tuning tuning
  exec python -B rank_e451.py fit "${common[@]}" --output "$selected" "${role_args[@]}"
  ;;
 rank)
  chosen=$(hash "$selected/selection.safe.json")
  for held in official-development official-test; do
   role_args=()
   append_role "$held" target
   python -B rank_e451.py rank "${common[@]}" --role "$held" --output "$root/rank-$held-v1" \
      --selection "$selected" --selection-sha256 "$chosen" "${role_args[@]}"
  done
  ;;
 *) exit 2 ;;
esac

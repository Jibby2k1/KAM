#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=9G
#SBATCH --time=00:08:00
#SBATCH --job-name=kam-e430-contract-blind-rank

set -euo pipefail
umask 077
root=$1
pin=$2
selected=$3
role=$4
case "$role" in
  official-development)
    token=bc95c488d24ce1a4eee8ab7d40c2dfbc9ce585a59efb121e462d406d7b7f30fb
    enc=e85fe65fec4942859879c25840d397be7c6dfbd9a94f44ec0ef9a7b06843909f
    lex=05015495c948a8b9b3686f41512d17b9157092f3272e26abbd3220ecc9c1da2d
    ;;
  official-test)
    token=fd09640e1358044269aebe1429f7a66a5fba8ddccf386026fd71657445283a11
    enc=097ed4afad93dcb346c7fd45a76a757d999d31884fe91824558722fc014c2791
    lex=0dbd94fddadcf005aaf9de4bb9b55387f3d7d0b82aa52d5640a4d4f2ff71309c
    ;;
   *) exit 2 ;;
esac
cd "$root/ranker-v1"
printf '%s  E430_RANKER.sha256\n' "$pin" | sha256sum -c --quiet
sha256sum -c --quiet E430_RANKER.sha256
module load pytorch/2.8.0
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -m 700 "$root/$role/bundle-v1"
cp "$root/$role/blind/"{tokens.private.npz,token-receipt.safe.json} "$root/$role/bundle-v1/"
cp "$root/$role/features-v1/"{features.private.npz,encoding.safe.json} "$root/$role/bundle-v1/"
chmod 600 "$root/$role/bundle-v1/"*
exec python -B contract_stage_e430.py rank --stage-sha256 "$pin" --device cuda --output "$root/$role/blind-rank-v1" \
 --role "$role" --selection-dir "$root/selection-v1" --selection-sha256 "$selected" \
 --held-bundle "$root/$role/bundle-v1" --held-token-pin "$token" --held-encoding-pin "$enc" \
 --held-lexical "$root/$role/lexical" --held-lexical-pin "$lex"

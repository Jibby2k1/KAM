#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=9G
#SBATCH --time=00:08:00
#SBATCH --job-name=kam-e433-known-template-rank
set -euo pipefail
umask 077
root=$1
pin=$2
parent=/blue/uf-dsi/rvalle1/kam_e430_contractnli_20261202_v1
e430_selection=c555ba9cc00fd6cd1c7ae06ef5f38cc98e63aa1ab12049dad4612cf8442b8247
cd "$root/source-v1"
printf '%s  E433_STAGE.sha256\n' "$pin" | sha256sum -c --quiet
sha256sum -c --quiet E433_STAGE.sha256
module load pytorch/2.8.0
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
selected=$(sha256sum "$root/selection-v1/selection.safe.json" | cut -d' ' -f1)
for role in official-development official-test; do
case "$role" in
  official-development)
    rank=21f93948727ff5710e29c34df5b05152557566c8da2cad3065fe32dc6933ac59
    token=bc95c488d24ce1a4eee8ab7d40c2dfbc9ce585a59efb121e462d406d7b7f30fb
    enc=e85fe65fec4942859879c25840d397be7c6dfbd9a94f44ec0ef9a7b06843909f
    lex=05015495c948a8b9b3686f41512d17b9157092f3272e26abbd3220ecc9c1da2d
    ;;
  official-test)
    rank=a0cf03dee226445a61e19202be6d93bd37dc7c821f3dbe3f7a0d2fc279cb3e61
    token=fd09640e1358044269aebe1429f7a66a5fba8ddccf386026fd71657445283a11
    enc=097ed4afad93dcb346c7fd45a76a757d999d31884fe91824558722fc014c2791
    lex=0dbd94fddadcf005aaf9de4bb9b55387f3d7d0b82aa52d5640a4d4f2ff71309c
    ;;
   *) exit 2 ;;
esac
mkdir -m 700 "$root/$role"
python -B stage_e433.py rank --stage-sha256 "$pin" --device cuda --output "$root/$role/blind-rank-v1" \
 --parent-e430-selection "$parent/selection-v1/selection.safe.json" --parent-e430-selection-sha256 "$e430_selection" \
 --selection-dir "$root/selection-v1" --selection-sha256 "$selected" \
 --parent-e430-rank-receipt "$parent/$role/blind-rank-v1/rank.safe.json" --parent-e430-rank-sha256 "$rank" \
 --role "$role" --held-bundle "$parent/$role/bundle-v1" --held-token-pin "$token" --held-encoding-pin "$enc" \
 --held-lexical "$parent/$role/lexical" --held-lexical-pin "$lex"
done

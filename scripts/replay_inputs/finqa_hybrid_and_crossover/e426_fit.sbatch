#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --qos=uf-dsi
#SBATCH --cpus-per-task=2
#SBATCH --mem=5G
#SBATCH --time=00:08:00
#SBATCH --job-name=kam-e426-finqa-blend-fit

set -euo pipefail
umask 077
root=$1
pin=$2
parent=/blue/uf-dsi/rvalle1/kam_e424_finqa_rank_20261202_v1
cd "$root/stage-v1"
printf '%s  E426_STAGE.sha256\n' "$pin" | sha256sum -c --quiet
sha256sum -c --quiet E426_STAGE.sha256
module load pytorch/2.8.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B fixture_e426.py > "$root/generated-hpg.safe.json"
exec python -B blend_e426.py fit --stage-sha256 "$pin" --output "$root/selection-v1" \
 --fit-bundle "$parent/bundles/fit" --fit-token-receipt-sha256 ac3f7254c01ed0d1744134af848c44ec3bdf9487e7519f3df698fca2aec9a1e5 \
 --fit-encoding-sha256 28b85a99d48894a162d5ddbb6743967937e9722a0f5fed41b64241fc3331d833 \
 --fit-label-receipt-sha256 f1b5768c36da63ade089cf664228a3af25159b7f25f0194543b84fe5509db21f \
 --fit-lexical-dir "$root/lexical/fit" --fit-lexical-sha256 6f931ecb63ff322d2deeaba77327888f5bd1b430e47a7558a871dcad67cce2cc \
 --tuning-bundle "$parent/bundles/tuning" --tuning-token-receipt-sha256 2480ea38c94e65d7665349a71696cf5e54c79625f763306a5500599e87eb6f57 \
 --tuning-encoding-sha256 cd6bdf643250ee41ecf6e1fb864c4eaad629be1212484a18e7cb66a53c4776f2 \
 --tuning-label-receipt-sha256 ac3d5d2cd978ad1f7cd7c2d06d7bd0fbbbbd0338a8490edbed2d414465deb307 \
 --tuning-lexical-dir "$root/lexical/tuning" --tuning-lexical-sha256 1855f35fc78aca550e7681b588d2a425d5e27a86b075979867e9a1f16d9db31b

#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:25:00
#SBATCH --job-name=kam-e428-finqa-twin-fit

set -euo pipefail
umask 077
root=$1
pin=$2
parent=/blue/uf-dsi/rvalle1/kam_e424_finqa_rank_20261202_v1
cd "$root/driver-v1"
printf '%s  E428_DRIVER.sha256\n' "$pin" | sha256sum -c --quiet
sha256sum -c --quiet E428_DRIVER.sha256
module load pytorch/2.8.0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B fixture_driver_e428.py --device cuda > "$root/generated-driver-gpu.safe.json"
exec python -B fit_e428.py --driver-sha256 "$pin" --device cuda --output "$root/selection-v1" \
 --parent-selection-dir "$parent/selection-v1" --parent-selection-sha256 3c377d4a8db899e66548878c9b0067ca5fa186e5fbda5f73359c0fe0a7d593d8 \
 --fit-bundle "$parent/bundles/fit" --fit-token-receipt-sha256 ac3f7254c01ed0d1744134af848c44ec3bdf9487e7519f3df698fca2aec9a1e5 \
 --fit-encoding-sha256 28b85a99d48894a162d5ddbb6743967937e9722a0f5fed41b64241fc3331d833 \
 --fit-label-receipt-sha256 f1b5768c36da63ade089cf664228a3af25159b7f25f0194543b84fe5509db21f \
 --fit-twins-dir "$root/numeric-pairs-v1/fit" --fit-twins-sha256 f8e66ef60d1d9563677bf4bb0d58d184eb1f515a13b11658efe9a31fe2848645 \
 --tuning-bundle "$parent/bundles/tuning" --tuning-token-receipt-sha256 2480ea38c94e65d7665349a71696cf5e54c79625f763306a5500599e87eb6f57 \
 --tuning-encoding-sha256 cd6bdf643250ee41ecf6e1fb864c4eaad629be1212484a18e7cb66a53c4776f2 \
 --tuning-label-receipt-sha256 ac3d5d2cd978ad1f7cd7c2d06d7bd0fbbbbd0338a8490edbed2d414465deb307 \
 --tuning-twins-dir "$root/numeric-pairs-v1/tuning" --tuning-twins-sha256 76e71448aaaf3b78e08fec67da1eb6a55e86750bf22bfce394cbe1bbd8187a9a

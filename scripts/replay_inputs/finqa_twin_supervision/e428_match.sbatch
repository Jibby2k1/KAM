#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --qos=uf-dsi
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:08:00
#SBATCH --job-name=kam-e428-finqa-twin-capacity

set -euo pipefail
umask 077
root=$1
pin=$2
parent=/blue/uf-dsi/rvalle1/kam_e424_finqa_rank_20261202_v1
cd "$root/stage-v1"
printf '%s  E428_STAGE.sha256\n' "$pin" | sha256sum -c --quiet
sha256sum -c --quiet E428_STAGE.sha256
module load pytorch/2.8.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B fixture_e428.py > "$root/generated-hpg.safe.json"
exec python -B match_e428_pairs.py --stage-sha256 "$pin" --output "$root/numeric-pairs-v1" \
 --fit-bundle "$parent/bundles/fit" --fit-token-receipt-sha256 ac3f7254c01ed0d1744134af848c44ec3bdf9487e7519f3df698fca2aec9a1e5 \
 --fit-encoding-sha256 28b85a99d48894a162d5ddbb6743967937e9722a0f5fed41b64241fc3331d833 \
 --fit-label-receipt-sha256 f1b5768c36da63ade089cf664228a3af25159b7f25f0194543b84fe5509db21f \
 --fit-edges-dir "$root/edges/fit" --fit-edges-sha256 d959307df399ecccbc72a9c1cbcca7dbdd9828c4767d0fda1916d6869df0c6cf \
 --tuning-bundle "$parent/bundles/tuning" --tuning-token-receipt-sha256 2480ea38c94e65d7665349a71696cf5e54c79625f763306a5500599e87eb6f57 \
 --tuning-encoding-sha256 cd6bdf643250ee41ecf6e1fb864c4eaad629be1212484a18e7cb66a53c4776f2 \
 --tuning-label-receipt-sha256 ac3d5d2cd978ad1f7cd7c2d06d7bd0fbbbbd0338a8490edbed2d414465deb307 \
 --tuning-edges-dir "$root/edges/tuning" --tuning-edges-sha256 6829011893d9d7fad3815a65ae517e6936161a53d762ddeba99f1e2ed18b58e7

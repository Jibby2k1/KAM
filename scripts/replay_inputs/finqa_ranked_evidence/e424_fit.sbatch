#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:25:00
#SBATCH --job-name=kam-e424-finqa-fit

set -euo pipefail
umask 077
root=$1
stage=$2
cd "$root/stage-v1"
printf '%s  E424_STAGE.sha256\n' "$stage" | sha256sum -c --quiet
sha256sum -c --quiet E424_STAGE.sha256
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
args=(--stage-sha256 "$stage"
      --fit-bundle "$root/bundles/fit"
      --fit-token-receipt-sha256 ac3f7254c01ed0d1744134af848c44ec3bdf9487e7519f3df698fca2aec9a1e5
      --fit-encoding-sha256 28b85a99d48894a162d5ddbb6743967937e9722a0f5fed41b64241fc3331d833
      --fit-label-receipt-sha256 f1b5768c36da63ade089cf664228a3af25159b7f25f0194543b84fe5509db21f
      --tuning-bundle "$root/bundles/tuning"
      --tuning-token-receipt-sha256 2480ea38c94e65d7665349a71696cf5e54c79625f763306a5500599e87eb6f57
      --tuning-encoding-sha256 cd6bdf643250ee41ecf6e1fb864c4eaad629be1212484a18e7cb66a53c4776f2
      --tuning-label-receipt-sha256 ac3d5d2cd978ad1f7cd7c2d06d7bd0fbbbbd0338a8490edbed2d414465deb307)
python -B fixture_e424.py --device cuda > "$root/generated-gpu.safe.json"
python -B preflight_finqa_e424.py "${args[@]}" > "$root/input-qualification.safe.json"
exec python -B fit_finqa_e424.py "${args[@]}" --device cuda --output "$root/selection-v1"

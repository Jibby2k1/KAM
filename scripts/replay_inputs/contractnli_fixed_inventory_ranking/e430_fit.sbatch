#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=15G
#SBATCH --time=00:30:00
#SBATCH --job-name=kam-e430-contract-fit

set -euo pipefail
umask 077
root=$1
pin=$2
cd "$root/ranker-v1"
printf '%s  E430_RANKER.sha256\n' "$pin" | sha256sum -c --quiet
sha256sum -c --quiet E430_RANKER.sha256
module load pytorch/2.8.0
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B fixture_e430.py --device cuda > "$root/generated-ranker-gpu.safe.json"
for role in fit tuning; do
  mkdir -m 700 "$root/$role/bundle-v1"
  cp "$root/$role/blind/"{tokens.private.npz,token-receipt.safe.json} "$root/$role/bundle-v1/"
  cp "$root/$role/features-v1/"{features.private.npz,encoding.safe.json} "$root/$role/bundle-v1/"
  chmod 600 "$root/$role/bundle-v1/"*
done
exec python -B contract_stage_e430.py fit --stage-sha256 "$pin" --device cuda --output "$root/selection-v1" \
 --fit-bundle "$root/fit/bundle-v1" --fit-token-pin 8e3a69a7285869f9cf571e1e9da8d56b0db8688749c7ee98d4e5133982ba6f79 \
 --fit-encoding-pin 5ecd26a1da4e932515fcf9ef0fcc0f752f078ab8e674e7865aa574fe6518c87c \
 --fit-lexical "$root/fit/lexical" --fit-lexical-pin 6de511687af12ce6978338912975e6f90c8cad6cf851d70a558811c6ce4813cc \
 --fit-labels "$root/train-labels/fit" --fit-labels-pin 4fba9c0b8039dd4c96428e07e6cd8347cb5d4e54fcf316c82cccba4726a33c06 \
 --tuning-bundle "$root/tuning/bundle-v1" --tuning-token-pin 5bcd1c43eaddb5ee5bf3a138d6cd77ee238ee24f8989c4869cc350c8d7895e0a \
 --tuning-encoding-pin 356dbe0c1479e762cc604a45e85b8443218a1ca11544274db8e398ff4cad4636 \
 --tuning-lexical "$root/tuning/lexical" --tuning-lexical-pin 7249c7a17017984df37872e415e0f36d238fd68ad3b2c3d3ca55b53c6ff125a2 \
 --tuning-labels "$root/train-labels/tuning" --tuning-labels-pin 4fba9c0b8039dd4c96428e07e6cd8347cb5d4e54fcf316c82cccba4726a33c06

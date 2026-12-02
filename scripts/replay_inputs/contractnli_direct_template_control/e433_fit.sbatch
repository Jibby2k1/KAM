#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --qos=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:15:00
#SBATCH --job-name=kam-e433-known-template-fit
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
python -B fixture_e433.py --device cuda > "$root/generated-gpu.safe.json"
exec python -B stage_e433.py fit --stage-sha256 "$pin" --device cuda --output "$root/selection-v1" \
 --parent-e430-selection "$parent/selection-v1/selection.safe.json" --parent-e430-selection-sha256 "$e430_selection" \
 --fit-bundle "$parent/fit/bundle-v1" --fit-token-pin 8e3a69a7285869f9cf571e1e9da8d56b0db8688749c7ee98d4e5133982ba6f79 \
 --fit-encoding-pin 5ecd26a1da4e932515fcf9ef0fcc0f752f078ab8e674e7865aa574fe6518c87c \
 --fit-lexical "$parent/fit/lexical" --fit-lexical-pin 6de511687af12ce6978338912975e6f90c8cad6cf851d70a558811c6ce4813cc \
 --fit-labels "$parent/train-labels/fit" --fit-labels-pin 4fba9c0b8039dd4c96428e07e6cd8347cb5d4e54fcf316c82cccba4726a33c06 \
 --tuning-bundle "$parent/tuning/bundle-v1" --tuning-token-pin 5bcd1c43eaddb5ee5bf3a138d6cd77ee238ee24f8989c4869cc350c8d7895e0a \
 --tuning-encoding-pin 356dbe0c1479e762cc604a45e85b8443218a1ca11544274db8e398ff4cad4636 \
 --tuning-lexical "$parent/tuning/lexical" --tuning-lexical-pin 7249c7a17017984df37872e415e0f36d238fd68ad3b2c3d3ca55b53c6ff125a2 \
 --tuning-labels "$parent/train-labels/tuning" --tuning-labels-pin 4fba9c0b8039dd4c96428e07e6cd8347cb5d4e54fcf316c82cccba4726a33c06

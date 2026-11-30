#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G

set -euo pipefail
export KAM_QASPER_RUNNER=sufficiency
exec bash "$PWD/qasper_open_answer.sbatch" "$@"

#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --qos=uf-dsi
#SBATCH --partition=hpg-milan
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --time=00:08:00
#SBATCH --job-name=kam-ropes-e333-grade
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
manifest=$2
baseline=$(cd "$3" && pwd)
prior=$(cd "$4" && pwd)
source=$5
baseline_work=$(cd "$6" && pwd)
prior_work=$(cd "$7" && pwd)
split_work=$(cd "$8" && pwd)
custody=$(cd "$9" && pwd)
output=${10}
cd "$stage"
printf '%s  E333_STAGE.sha256\n' "$manifest" | sha256sum -c --quiet
sha256sum -c E333_STAGE.sha256 --quiet
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
args=(--e314-stage "$baseline" --e324-stage "$prior" --source "$source" --e314-work "$baseline_work"
      --e324-work "$prior_work" --split-work "$split_work" --gold "$custody/gold.json"
      --author "$custody/author-evaluate-ropes.py" --output "$output")
exec python -B grade_e333.py "${args[@]}"

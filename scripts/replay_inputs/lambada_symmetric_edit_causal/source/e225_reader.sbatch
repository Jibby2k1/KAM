#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --job-name=kam-e225-lambada-causal
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:25:00
set -euo pipefail
umask 077
[[ "$#" == 9 ]] || { printf '%s\n' 'Expected E225 stage, E214 source, E222 source, model, exact blind E214 wire, fresh output parent, E222 receipt, E222 receipt SHA and exact E225 manifest SHA.' >&2; exit 2; }
stage=$(cd "$1" && pwd)
prior=$(cd "$2" && pwd)
edit=$(cd "$3" && pwd)
model=$(cd "$4" && pwd)
blind=$5
out=$(cd "$6" && pwd)
receipt=$7
pin=$8
cd "$stage"
test "$(sha256sum E225_STAGE.sha256 | cut -d' ' -f1)" = "$9"
sha256sum -c E225_STAGE.sha256 --quiet
sha256sum -c PRE_GENERATED_E225.sha256 --quiet
test "$(sha256sum "$receipt" | cut -d' ' -f1)" = "$pin"
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$edit:$prior:$model:$model/runtime:$model/repo/scripts:$model/repo"
exec python -B run_e225.py --model-root "$model" --work "$out/run-${SLURM_JOB_ID:?}" --held "$blind" \
  --e222-receipt "$receipt" --e222-pin "$pin"

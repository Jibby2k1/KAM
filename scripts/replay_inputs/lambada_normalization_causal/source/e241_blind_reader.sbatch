#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --job-name=kam-e241-late-norm
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:25:00
set -euo pipefail
umask 077
[[ "$#" == 9 ]] || { printf '%s\n' 'Expected E241, E232 v2, E225, E222, E214, model, exact blind wire, existing output parent, stage manifest SHA' >&2; exit 2; }
stage=$(cd "$1" && pwd)
rms=$(cd "$2" && pwd)
causal=$(cd "$3" && pwd)
edit=$(cd "$4" && pwd)
prior=$(cd "$5" && pwd)
model=$(cd "$6" && pwd)
blind=$7
out=$(cd "$8" && pwd)
manifest=$9
cd "$stage"
test "$(sha256sum E241_STAGE.sha256 | cut -d' ' -f1)" = "$manifest"
sha256sum -c E241_STAGE.sha256 --quiet
sha256sum -c PRE_RUN_E241.sha256 --quiet
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$rms:$causal:$edit:$prior:$model:$model/runtime:$model/repo/scripts:$model/repo"
python -B fixture_e241.py --output "$out/e241-fixture-${SLURM_JOB_ID:?}.json"
cmp generated-e241-cpu.json "$out/e241-fixture-${SLURM_JOB_ID:?}.json"
exec timeout --kill-after=10s 1330s python -B run_e241.py --model-root "$model" --blind "$blind" \
    --work "$out/e241-blind-${SLURM_JOB_ID:?}" --manifest "$manifest"

#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --job-name=kam-e232-rms-final-v2
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:15:00
set -euo pipefail
umask 077
[[ "$#" == 8 ]] || { printf '%s\n' 'Expected E232 source, E225 source, E222 source, E214 source, registered model root, exact E222 generated receipt, existing output parent, stage manifest SHA.' >&2; exit 2; }
stage=$(cd "$1" && pwd)
causal=$(cd "$2" && pwd)
edit=$(cd "$3" && pwd)
prior=$(cd "$4" && pwd)
model=$(cd "$5" && pwd)
receipt=$(realpath "$6")
out=$(cd "$7" && pwd)
manifest=$8
cd "$stage"
test "$(sha256sum E232_STAGE.sha256 | cut -d' ' -f1)" = "$manifest"
sha256sum -c E232_STAGE.sha256 --quiet
sha256sum -c PRE_GENERATED_E232.sha256 --quiet
e222=9f34a56b2bf52be34ad9612737478db9caa2cced0091ac859a59935936ed87d7
test "$(sha256sum "$receipt" | cut -d' ' -f1)" = "$e222"
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$causal:$edit:$prior:$model:$model/runtime:$model/repo/scripts:$model/repo"
run="$out/e232-v2-generated-${SLURM_JOB_ID:?}"
mkdir -m 700 "$run"
python -B fixture_e232.py --output "$run/host-replay.json"
cmp "$stage/generated-e232-cpu.json" "$run/host-replay.json"
set +e
timeout --kill-after=10s 730s python -B run_generated_e232.py --model-root "$model" --e222-receipt "$receipt" \
    --e222-sha "$e222" --output "$run/admission.json"
runner_status=$?
verify_status=2
if [[ -f "$run/admission.json" ]] && { [[ "$runner_status" == 0 ]] || [[ "$runner_status" == 2 ]]; }; then
    python -B verify_e232.py --admission "$run/admission.json" --summary "$run/summary.json"
    verify_status=$?
fi
set -e
printf 'runner_exit=%s\nverifier_exit=%s\n' "$runner_status" "$verify_status" > "$run/process-status.txt"
if [[ "$runner_status" != 0 ]]; then exit "$runner_status"; fi
exit "$verify_status"

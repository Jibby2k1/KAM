#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH
[[ $# == 2 && "${SLURM_JOB_PARTITION:?}" == hpg-rtx6000 ]]
[[ "${SLURM_JOB_ACCOUNT:?}" == uf-dsi || "$SLURM_JOB_ACCOUNT" == joel.harley ]]
[[ "$2" == 0 || "$2" == 2 ]]
[[ "${SLURM_ARRAY_TASK_ID:?}" =~ ^[01]$ && "${SLURM_JOB_ID:?}" =~ ^[1-9][0-9]*$ ]]
worker=$((SLURM_ARRAY_TASK_ID+$2))
stage=${SLURM_SUBMIT_DIR:?}
base=/blue/uf-dsi/$USER
root=/blue/bala1s/$USER/kam_nonlinear_natural
[[ "$stage" == "$base"/kam_hotpot_finite_rank_history_v1.* ]]
cd "$stage"
for d in "$stage" "$stage/logs" "$stage/results"; do
    [[ -d "$d" && ! -L "$d" && -O "$d" && "$(stat -c %a "$d")" == 700 ]]
done
printf '%s  %s\n' "$1" SOURCE.sha256 \
    75b2dac5842816ba96df83db76b18a0f5f4e227ebed7e2c3098a58f14a96e16f "$root/coverage_gate_v1/run_kam_fullwiki_native_compare.py" \
    ad7030771ed233f6d30dfe2eb466a9d96787858fb9e4359ce129548ec109558c "$root/coverage_gate_v1/run_kam_natural_feasibility.py" \
    5dfb0363cd0243be179c03bcaafd1542d0fbb95e8cbcf575fff3e229342adc2f "$root/assets/encoder/config.json" \
    45bfa60070649aae2244fbc9d508537779b93b6f353c17b0f95ceccb1c5116c1 "$root/assets/encoder/model.safetensors" \
    d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66 "$root/assets/encoder/tokenizer.json" \
    ae83fa6ca0333117ff12606020af925d648667ef70d92ff7f27d781ba0ca4544 "$root/assets/encoder/tokenizer_config.json" \
    b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3 "$root/assets/encoder/special_tokens_map.json" \
    07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3 "$root/assets/encoder/vocab.txt" \
    | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
(
    cd "$root/native_sentence_refit_v1"
    printf '%s  %s\n' ea18f04dc35df3380cd034708ca2c5932d430ffdf30b89bcd60ed663ce869d87 staged.sha256 | sha256sum --strict --quiet -c
    sha256sum --strict --quiet -c staged.sha256
)
module purge
module load pytorch/2.8.0
export PYTHONPATH="$stage:$root/native_sentence_refit_v1:$root/coverage_gate_v1:$root/fullwiki_native_v1/python"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=6 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
python -B fixture_rank.py >&2
out="$stage/results/worker-$worker-$SLURM_JOB_ID"
mkdir -m 700 "$out"
exec python -Bu replay_rank.py --root "$root" --worker "$worker" --output "$out"

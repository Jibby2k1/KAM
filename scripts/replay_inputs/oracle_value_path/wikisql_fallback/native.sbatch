#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
mode=$2
cd "$stage"
[[ $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256
module load pytorch/2.8.0
source "/blue/uf-dsi/$USER/venvs/kam/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
prior=/blue/uf-dsi/$USER/kam_oracle_address_value_v2
(cd "$prior" && sha256sum -c --quiet SOURCE.sha256)
export PYTHONPATH="$prior:$prior/runtime/scripts:$prior/runtime"

case "$mode" in
    competence|intervention|short_competence|short-intervention)
        seeds=(731201 731211 731221)
        id=${SLURM_ARRAY_TASK_ID:?Missing array index}
        [[ $id =~ ^[0-2]$ ]]
        base=/blue/bala1s/$USER
        args=(--root "$base/kam_llama3_factorial_v1" --source "$base/kam_live_token_factorial_nov28_v1"
              --work "$base/kam_evidence_loss_nov28_v1" --stage "$stage" --seed "${seeds[id]}")
        case "$mode" in
            competence) exec python -B native_competence.py "${args[@]}" ;;
            short_competence) exec python -B native_competence.py "${args[@]}" --compact ;;
            intervention)
                exec python -B native_intervene.py "${args[@]}" \
                    --competence-reference "$stage/competence-${seeds[id]}.private.json" ;;
            short-intervention)
                exec python -B native_short_intervene.py "${args[@]}" \
                    --competence-reference "$stage/short_competence-${seeds[id]}.private.json" ;;
        esac
        ;;
    reduce-competence|reduce-intervention|reduce-short_competence|reduce-short-intervention)
        exec python -B native_metrics.py "$stage" "${mode#reduce-}"
        ;;
    *) exit 2 ;;
esac

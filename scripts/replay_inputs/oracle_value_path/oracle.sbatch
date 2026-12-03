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
export PYTHONPATH="$stage/runtime/scripts:$stage/runtime"
base=/blue/bala1s/$USER
args=(--root "$base/kam_llama3_factorial_v1" --source "$base/kam_live_token_factorial_nov28_v1"
      --work "$base/kam_evidence_loss_nov28_v1" --out "$stage")

case "$mode" in
    pilot)
        exec python -B evaluate.py "${args[@]}" --seed 731201 --pilot
        ;;
    held)
        seeds=(731201 731211 731221)
        id=${SLURM_ARRAY_TASK_ID:?Missing array index}
        [[ $id =~ ^[0-2]$ && -s pilot-731201.safe.json ]]
        exec python -B evaluate.py "${args[@]}" --seed "${seeds[id]}"
        ;;
    reduce)
        exec python -B reduce_results.py --out assessment.safe.json \
            held-731201.private.json held-731211.private.json held-731221.private.json
        ;;
    *) exit 2 ;;
esac

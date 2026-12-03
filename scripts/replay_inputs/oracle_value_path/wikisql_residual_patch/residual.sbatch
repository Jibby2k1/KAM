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
wiki=/blue/uf-dsi/$USER/kam_wikisql_strict_compact_v1
(cd "$prior" && sha256sum -c --quiet SOURCE.sha256)
(cd "$wiki" && sha256sum -c --quiet SOURCE.sha256)
export PYTHONPATH="$stage:$wiki:$prior:$prior/runtime/scripts:$prior/runtime"

case "$mode" in
    held)
        seeds=(731201 731211 731221)
        id=${SLURM_ARRAY_TASK_ID:?Missing array index}
        [[ $id =~ ^[0-2]$ ]]
        base=/blue/bala1s/$USER
        exec python -B residual_patch.py --root "$base/kam_llama3_factorial_v1" \
            --source "$base/kam_live_token_factorial_nov28_v1" --work "$base/kam_evidence_loss_nov28_v1" \
            --stage "$stage" --seed "${seeds[id]}" \
            --geometry-output "$stage/parameter-geometry-${seeds[id]}.safe.json"
        ;;
    reduce)
        exec python -B reduce_patch.py "$stage"
        ;;
    *) exit 2 ;;
esac

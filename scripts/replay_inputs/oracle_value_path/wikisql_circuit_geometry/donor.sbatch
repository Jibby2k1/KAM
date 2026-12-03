#!/usr/bin/env bash
set -euo pipefail
umask 077

stage=$1
mode=$2
cd "$stage"
[[ $(stat -c %a .) == 700 ]]
sha256sum -c --quiet SOURCE.sha256

if [[ $mode == reduce ]]; then
    exec bash donor_reduce.sbatch "$stage"
fi
[[ $mode == held ]]

module load pytorch/2.8.0
source "/blue/uf-dsi/$USER/venvs/kam/bin/activate"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
prior=/blue/uf-dsi/$USER/kam_oracle_address_value_v2
wiki=/blue/uf-dsi/$USER/kam_wikisql_strict_compact_v1
residual=/blue/uf-dsi/$USER/kam_wikisql_residual_patch_v1
for reference in "$prior" "$wiki" "$residual"; do
    (cd "$reference" && sha256sum -c --quiet SOURCE.sha256)
done
export PYTHONPATH="$stage:$residual:$wiki:$prior:$prior/runtime/scripts:$prior/runtime"

seeds=(731201 731211 731221)
index=${SLURM_ARRAY_TASK_ID:?Missing array index}
[[ $index =~ ^[0-2]$ ]]
seed=${seeds[index]}
base=/blue/bala1s/$USER
exec python -B donor_order.py --root "$base/kam_llama3_factorial_v1" \
    --source "$base/kam_live_token_factorial_nov28_v1" --work "$base/kam_evidence_loss_nov28_v1" \
    --stage "$stage" --seed "$seed" \
    --competence-reference "$residual/short_competence-$seed.private.json" \
    --protected-reference "$residual/short-intervention-$seed.private.json" \
    --residual-reference "$residual/residual-patch-$seed.private.json"

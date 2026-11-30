#!/usr/bin/env bash
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G

set -euo pipefail
module load pytorch/2.8.0
base=${KAM_HPG_ROOT:?Export KAM_HPG_ROOT with the existing KAM workspace path}
work=$PWD
prior=$base/kam_evidence_loss_nov28_v1
model=$base/kam_llama3_factorial_v1
source=$base/kam_live_token_factorial_nov28_v1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCHINDUCTOR_CACHE_DIR="$base/kam_sparse_adaptation_nov28_v1/inductor-cache"
export TRITON_CACHE_DIR="$base/kam_sparse_adaptation_nov28_v1/triton-cache"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$work:$prior/conditioned-compact-source:$prior/conditioned-native-retrieval-source:$prior/compact-retrieve-source:$prior/native-generation-source:$prior/answer-abstention-source:$prior/candidate-free-source:$prior/paired-sufficiency-source:$prior:$base/kam_sparse_adaptation_nov28_v1:$base/kam_route_distill_nov28_v1:$base/kam_attention_transfer_nov28_v1:$base/kam_long_hotpot_transfer_nov28_v1:$base/kam_query_window_nov28_v1:$base/kam_evidence_fallback_nov28_v1:$base/kam_first_block_nov28_v1:$base/kam_backbone_shortlist_nov28_v1:$base/kam_long_sparse_nov28_v1:$model:$model/runtime:$model/repo/scripts:$model/repo"
split=${1:?Specify dev or test}
if [[ "${KAM_QASPER_RUNNER:-open-answer}" == sufficiency ]]; then
    case "$split" in
        train) shards=5 ;;
        calibration) shards=3 ;;
        test) shards=6 ;;
        *) exit 64 ;;
    esac
    index=${SLURM_ARRAY_TASK_ID:?Set a Slurm array index for the sufficiency shards}
    seeds=(731201 731211 731221)
    exec python -B "$work/eval_kam_qasper_sufficiency.py" "$model" "$source" "$prior" "$work" \
        "${seeds[index / shards]}" "$split" "$((index % shards))"
elif [[ "${KAM_QASPER_RUNNER:-open-answer}" == abstention ]]; then
    [[ "$split" == dev || "$split" == test ]]
    index=${SLURM_ARRAY_TASK_ID:?Set a Slurm array index for the abstention shards}
    seeds=(731201 731211 731221)
    exec python -B "$work/eval_kam_qasper_abstention.py" "$model" "$source" "$prior" "$work" \
        "${seeds[index / 8]}" "$split" "$((index % 8))"
elif [[ "$split" == dev ]]; then
    args=(731201 dev)
else
    [[ "$split" == test ]]
    index=${SLURM_ARRAY_TASK_ID:?Set a Slurm array index for the test shards}
    seeds=(731201 731211 731221)
    args=("${seeds[index / 24]}" test "$((index % 24))")
fi
exec python -B "$work/eval_kam_qasper_open_answer.py" "$model" "$source" "$prior" "$work" "${args[@]}"

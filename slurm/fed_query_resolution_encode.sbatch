#!/usr/bin/env bash
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=00:08:00

set -euo pipefail
root="${KAM_HPG_ROOT:?}"
stage="$root/kam_fed_query_resolution_dec01_v1/encoding"
parent="$root/kam_revision_fed_holdout_dec01_v1"
features="$root/kam_revision_encoder_dec01_v1"
heads="$root/kam_revision_memory_heads_dec01_v1"
qasper="$root/kam_qasper_sufficiency_nov29_v1"
transfer="$root/kam_local_mixer_transfer_dec01_v1"
cd "$stage"
source <(head -n 9 "$qasper/control/qasper_sufficiency_cpu.sbatch")
export PYTHONPATH="$stage:$parent:$features:$heads:$transfer:$qasper:$qasper/control:$PYTHONPATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
test ! -e "$stage/test-gold.json"
test ! -e "$stage/test-stores.json"
exec python -B encode_kam_fed_query_resolution.py "$stage" "$parent/revision-fed-transfer-manifest.json" "$features" "$model"

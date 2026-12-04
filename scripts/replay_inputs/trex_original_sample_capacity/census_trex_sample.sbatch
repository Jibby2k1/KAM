#!/bin/bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE PYTHONPATH

[[ $# -ge 2 && "$2" =~ ^[a-f0-9]{64}$ && "${SLURM_JOB_PARTITION:?}" == hpg-default && -z "${SLURM_JOB_GPUS:-}" ]]
phase=$1
pin=$2
stage=$SLURM_SUBMIT_DIR
base=/blue/uf-dsi/$USER
outputs=$base/kam_trex_original_sample_results_v1
source=$base/kam_trex_original_sample_data_v1/T-REx_json_sample.zip
legacy=$base/kam_nq_publisher_train_hf_v1
ledger=$base/kam_nq_publisher_train_history_v1/projection-54141634/extra-history.private.json
ledger_pin=15e72f002db7dad9e780d31f62d872105d46a5953117288551c4c94212aa0d5b
cd "$stage"
printf '%s  %s\n' "$pin" SOURCE.sha256 d38a0d1d6f6d2dbbedd1c99ef2c59e6474cb71641b97e4c8662997c61b53a528 "$source" \
  eb0abe3c59fb54056cb0b6faf015fa409d4ecf4e74c4a9736dee302d5956c194 "$legacy/SOURCE.sha256" \
  "$ledger_pin" "$ledger" | sha256sum --strict --quiet -c
sha256sum --strict --quiet -c SOURCE.sha256
(cd "$legacy" && sha256sum --strict --quiet -c SOURCE.sha256)

module load pytorch/2.8.0
source "$base/venvs/kam/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONPATH="$stage"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

python -B -W error fixture_trex_census.py
python -B -W error fixture_historical_alias_bridge.py --legacy-code-dir "$legacy"
case "$phase" in
  seal)
    [[ $# == 2 ]]
    exec python -B -W error run_trex_census.py seal --archive "$source" --output "$outputs/source-seal-$SLURM_JOB_ID.safe.json"
    ;;
  census)
    [[ $# == 4 && "$3" =~ ^[1-9][0-9]*$ && "$4" =~ ^[a-f0-9]{64}$ ]]
    exec python -B -W error run_trex_census.py census --archive "$source" --seal "$outputs/source-seal-$3.safe.json" \
      --seal-sha256 "$4" --legacy-code-dir "$legacy" --nq-manifests "$legacy/manifests" \
      --legacy-history-ledger "$ledger" --legacy-history-ledger-sha256 "$ledger_pin" \
      --output "$outputs/source-census-$SLURM_JOB_ID.safe.json"
    ;;
  *) exit 64 ;;
esac

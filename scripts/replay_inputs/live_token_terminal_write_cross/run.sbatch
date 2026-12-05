#!/usr/bin/env bash
set -euo pipefail
umask 077
unset PYTHONHOME PYTHONOPTIMIZE
[[ $# == 2 && $2 =~ ^[0-9a-f]{64}$ ]]
cd -- "$1"
stage=$(pwd -P)
[[ -O . && -f SOURCE.sha256 && ! -L SOURCE.sha256 ]]
(( (8#$(stat -c %a .) & 0777) == 0700 ))
runtime="/blue/uf-dsi/$USER"
reference="$runtime/kam_twowiki_native_score_v1"
prior="$runtime/kam_twowiki_native_write_geometry_v1.ndfenpNB"
work="/blue/bala1s/$USER/kam_live_token_factorial_nov28_v1"
model="/blue/bala1s/$USER/kam_llama3_factorial_v1"
pin() { printf '%s  %s\n' "$1" "$2" | sha256sum --strict --quiet -c; }
pin "$2" SOURCE.sha256
sha256sum --strict --quiet -c SOURCE.sha256
pin f2a78bfa05c1d985b378c100a0a915ee033eb40dde42f71b8988c4d40397b16d "$reference/SOURCE.sha256"
(cd "$reference" && sha256sum --strict --quiet -c SOURCE.sha256)
pin 9b7411f2fddfd5b0af893684d74a67eae67813e5388c434aae33f30f2aac1246 "$reference/ARCHIVED_NATIVE.sha256"
(cd "$reference" && sha256sum --strict --quiet -c ARCHIVED_NATIVE.sha256)
pin 0cc645e5e98c3d2ee34135e3139ce9508c9b105b0cf449dab4ba3524fdcec405 "$prior/SOURCE.sha256"
(cd "$prior" && sha256sum --strict --quiet -c SOURCE.sha256)
manifest="$runtime/kam_hotpot_weight_observation_v1/EVALUATOR.sha256"
pin a69a38ee8a28c7df25ce3278573da085a13f1397a0979054b82d82aa511821b2 "$manifest"
(cd "$work" && sha256sum --strict --quiet -c "$manifest")
case "$SLURM_ARRAY_TASK_ID" in
    0) seed=731201 ;;
    1) seed=731211 ;;
    2) seed=731221 ;;
    *) exit 2 ;;
esac
module load pytorch/2.8.0
source "$runtime/venvs/kam/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$stage:$reference:$prior:$reference/archived-native/scripts:$reference/archived-native"
python -B fixture.py
exec python -B cross.py --out "$stage" --model "$model" --work "$work" --scored "$reference" \
    --prior "$prior" --seed "$seed" --source "$2"

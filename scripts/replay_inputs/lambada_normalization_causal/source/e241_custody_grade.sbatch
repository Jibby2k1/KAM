#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-milan
#SBATCH --job-name=kam-e241-grade
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:06:00
set -euo pipefail
umask 077
[[ "$#" == 13 ]] || { printf '%s\n' 'Expected E241, E232 v2, E225, E222, E214, sealed E241 run, sealed E225 run, sealed E200 run, E222 receipt, separate roles, fresh aggregate, E241 seal SHA, E241 manifest SHA' >&2; exit 2; }
stage=$(cd "$1" && pwd)
rms=$(cd "$2" && pwd)
causal=$(cd "$3" && pwd)
edit=$(cd "$4" && pwd)
prior=$(cd "$5" && pwd)
run=$6
historical=$7
baseline=$8
receipt=$9
shift 9
roles=$1
aggregate=$2
seal=$3
manifest=$4
cd "$stage"
test "$(sha256sum E241_STAGE.sha256 | cut -d' ' -f1)" = "$manifest"
sha256sum -c E241_STAGE.sha256 --quiet
sha256sum -c PRE_RUN_E241.sha256 --quiet
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$rms:$causal:$edit:$prior"
exec python -B grade_e241.py --run "$run" --e225-run "$historical" --e200-run "$baseline" \
    --e222-receipt "$receipt" --roles "$roles" --output "$aggregate" --seal "$seal" --manifest "$manifest"

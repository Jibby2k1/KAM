#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-milan
#SBATCH --job-name=kam-e226-gap-serve-grade
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --time=00:10:00
set -euo pipefail
umask 077
root=${1:?registered E226 output root}
e209=${2:?registered E209 source}
work=${3:?existing custody work root}
stage="$root/source"
cd "$work"
sha256sum -c GRADE_E226.sha256 --quiet
(cd "$stage" && sha256sum -c E226_STAGE.sha256 --quiet)
(cd "$e209/source" && sha256sum -c E209_READER_STAGE.sha256 --quiet && sha256sum -c E191_READER_INPUTS.sha256 --quiet)
module load pytorch/2.8.0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$work:$stage:$e209/source"
pin=$(python -B terminal_index_e226.py --plan "$e209/source/plan.json" --run-parent "$root/result" --output terminals.json)
nativegrade="$e209/held-grade-after-seal-v1/source-qualified/held"
exec python -B grade_e226.py --terminals "$work/terminals.json" --terminal-index-pin "$pin" \
  --assignments "$stage/opaque-assignment.json" --assignments-pin 42ef5225910d6665f131d3f977baeebe3786abf91298c028e044b627b97d7b27 \
  --run "$e209/result-held/held-53750769" --source "$e209/held-input/role-source-receipt.json" \
  --blind-source "$nativegrade/reader-private/source.json" --gold "$nativegrade/scorer-private/labels.json" \
  --seal a80c24163870c0f6d77dcc61f2b28ecea5f7239d589afd581d3acdead08100dc \
  --terminal-pin 45996286e919bea1f6342a38d74be4b9a97b8db3034ad0b7bf562ba0ab92e104 \
  --offset-file "$e209/offset-fit-after-calibration-seal-v1/offsets.json" \
  --offset-pin 81da5ab8580635826eb2fc5589fff0b59d5867f40eadd2c345cf9d934ff0705d \
  --dev-decision "$e209/calibration-grade-after-offset-seal-v1/decision.json" \
  --dev-pin a17ad4f8fd0f5117f905d080406dd9cbace8687a9724121b9b346f8ae2821ac8 \
  --output "$work/aggregate.json"

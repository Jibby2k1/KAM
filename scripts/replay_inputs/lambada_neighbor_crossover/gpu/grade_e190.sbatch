#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-milan
#SBATCH --job-name=kam-e190-sealed-grade
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:06:00
set -euo pipefail
umask 077
stage=$1
new=$2
old=$3
roles=$4
digest=$5
out=$6
cd "$stage"
sha256sum -c E190_STAGE.sha256 --quiet
sha256sum -c INHERITED_E180.sha256 --quiet
test "$(sha256sum "$new/score-seal.json" | cut -c1-64)" = "$digest"
test "$(sha256sum "$old/score-seal.json" | cut -c1-64)" = a48a994de7caa3dc83eaf9d584e3147090119ecb3d572e1620f773ba304f107d
test "$(sha256sum "$roles" | cut -c1-64)" = 48234578e826d2f1a2f45b60be117e498d000cd592e94ef2ebcae05203e8758c
module load pytorch/2.8.0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$stage"
exec python -B grade_crossover.py --new-run "$new" --seal-sha "$digest" --original-run "$old" --roles "$roles" --output "$out"

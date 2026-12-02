#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=00:18:00
#SBATCH --job-name=kam-e249-source
set -euo pipefail
umask 077
stage=$(cd "$1" && pwd)
archive=$2
projection=$3
projection_receipt=$4
projection_receipt_sha=$5
out=$6
stage_sha=$7
python_path=${8:-/blue/uf-dsi/rvalle1/venvs/kam/bin/python}
archives=/blue/bala1s/rvalle1/kam_general_long_v1/source
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
cd "$stage"
printf '%s  %s\n' "$stage_sha" E249_SOURCE_STAGE.sha256 | sha256sum -c --quiet
sha256sum -c E249_SOURCE_STAGE.sha256 --quiet
"$python_path" -B -c 'import platform, pyarrow; print("source Python",platform.python_version(),"PyArrow",pyarrow.__version__)'
printf '%s  %s\n' "$projection_receipt_sha" "$projection_receipt" | sha256sum -c --quiet
map_sha=$("$python_path" -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["title_projection_sha256"])' "$projection_receipt")
exec "$python_path" -B qualify_e249.py --candidate "$archive" --prior-train "$archives/wiki-train.parquet" \
    --prior-validation "$archives/wiki-validation.parquet" --prior-test "$archives/wiki-test.parquet" \
    --title-projection "$projection" --title-projection-sha256 "$map_sha" --projection-receipt "$projection_receipt" \
    --projection-receipt-sha256 "$projection_receipt_sha" --output-root "$out"

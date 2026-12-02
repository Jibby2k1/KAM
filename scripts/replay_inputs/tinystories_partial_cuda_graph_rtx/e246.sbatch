#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --job-name=kam-e246-rtx-graphs
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:06:00
set -euo pipefail
umask 077
script_root=$1
stage_sha=$2
e229=$3
e244=$4
cd "$script_root"
printf '%s  E246_STAGE.sha256\n' "$stage_sha" | sha256sum -c --quiet
sha256sum -c E246_STAGE.sha256 --quiet
(cd "$e244" && printf '%s  E244_STAGE.sha256\n' 9766081d3552655a5e126f283bb2afd959f2c43eea4afc6f930cc4f853a94b67 | sha256sum -c --quiet && sha256sum -c E244_STAGE.sha256 --quiet)
e229_fit_stage=c6e3e9e96537bea8a47753a1b9a51ee430e6c60fbbef2ed2941f2b0b5684c6c2
e229_fit_lock=5ee6ad90121cfa3628c598cfd69a916fedc361078abfb3819375db4301b3ae7a
(cd "$e229" && printf '%s  %s\n' "$e229_fit_stage" E229_FIT_STAGE.sha256 | sha256sum -c --quiet && sha256sum -c E229_FIT_STAGE.sha256 --quiet)
source "$e229/e229_fit_env.sh"
e229_prepare "$e229" "$e229_fit_stage" "$e229_fit_lock"
module load pytorch/2.8.0
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH="$e244:$e229"
ref=$(cat "$script_root/E244_SOURCE_PIN.txt")
exec python -B "$script_root/graph_rtx.py" --fit-lock "$e229_fit_lock" --history "$history" --ld02 "$ld02" --e244-reader-sha256 "$ref" --output "$script_root/aggregate.json"

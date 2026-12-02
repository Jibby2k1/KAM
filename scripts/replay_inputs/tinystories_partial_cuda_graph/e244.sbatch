#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --job-name=kam-e244-partial-graphs
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:06:00
set -euo pipefail
umask 077
script_root=$1
stage_sha=$2
e229=$3
cd "$script_root"
printf '%s  E244_STAGE.sha256\n' "$stage_sha" | sha256sum -c --quiet
sha256sum -c E244_STAGE.sha256 --quiet
e229_fit_stage=c6e3e9e96537bea8a47753a1b9a51ee430e6c60fbbef2ed2941f2b0b5684c6c2
e229_fit_lock=5ee6ad90121cfa3628c598cfd69a916fedc361078abfb3819375db4301b3ae7a
(cd "$e229" && printf '%s  %s\n' "$e229_fit_stage" E229_FIT_STAGE.sha256 | sha256sum -c --quiet && sha256sum -c E229_FIT_STAGE.sha256 --quiet)
source "$e229/e229_fit_env.sh"
e229_prepare "$e229" "$e229_fit_stage" "$e229_fit_lock"
module load pytorch/2.8.0
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH="$e229"
exec python -B "$script_root/partial_graph.py" --fit-lock "$e229_fit_lock" --history "$history" --ld02 "$ld02" --output "$script_root/aggregate.json"

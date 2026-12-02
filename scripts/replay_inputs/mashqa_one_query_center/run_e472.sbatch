#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:20:00
set -euo pipefail
umask 077
root=$1
phase=$2
orig=/blue/uf-dsi/rvalle1/kam_e451_mashqa_ranker_20261202_v1
stock=/blue/uf-dsi/rvalle1/kam_e470_stock_unused_20261202_v1
pin=d2143c8b5e56a132d1f062898887e4f816fe89b3faa711dd9f4be55c55cd9aa8
provision=45a3d88961dd57a3b29182af3bc4a485daaa7599ca8d52435c6eb5c84c37095e
hash() { sha256sum "$1" | cut -d ' ' -f 1; }
cd "$root/source"
printf '%s  E472_STAGE.sha256\n' "$pin" | sha256sum -c --quiet
sha256sum -c --quiet E472_STAGE.sha256
module load pytorch/2.8.0
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
common=(--stage-sha256 "$pin" --e451-source "$orig/source-v1" --e450-handoff "$orig/compute-v1/handoff.safe.json"
 --e451-selection "$orig/selection-v1" --config "$root/$phase-config.json")
case "$phase" in
  fit)
    exec python -B wrapper_e472.py fit "${common[@]}" --provision "$root/provision" --provision-sha256 "$provision" --output "$root/fit-v1"
    ;;
  calibrate)
    exec python -B wrapper_e472.py calibrate "${common[@]}" --provision "$root/provision" --provision-sha256 "$provision" \
     --fit "$root/fit-v1" --fit-sha256 "$(hash "$root/fit-v1/fit.safe.json")" --device cuda --output "$root/calibration-v1"
    ;;
  rank)
    exec python -B wrapper_e472.py rank "${common[@]}" --fit "$root/fit-v1" --fit-sha256 "$(hash "$root/fit-v1/fit.safe.json")" \
     --calibration "$root/calibration-v1" --calibration-sha256 "$(hash "$root/calibration-v1/calibration.safe.json")" \
     --e470-rank-sha256 "$(hash "$stock/rank-v1/rank.safe.json")" \
     --e470-stage-sha256 705022999e84bd461a053d356ff690ec068928772e7d24e58b26d10df2f554b9 \
     --e470-protocol-sha256 eca1d8d71257d839156e9d8b1fda3403f7aa20645a0107b8e77d31a4df4b064a \
     --device cuda --output "$root/rank-v1"
    ;;
  *) exit 2 ;;
esac

#!/bin/sh
#SBATCH --job-name=kam-e465-fp64
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
set -eu
stage=${1:?absolute sealed E465 stage}
python=${2:?absolute Python executable in approved runtime}
device=${3:?cpu or cuda}
result=${4:?new absolute result file}
manifest_pin=${5:?expected SHA256 of E465_STAGE.sha256}
gpu_match=${6:-}
case "$stage:$python:$result" in /*:/*:/*) ;; *) printf '%s\n' 'E465 requires absolute paths.' >&2; exit 64;; esac
case "$device" in cpu|cuda) ;; *) printf '%s\n' 'E465 expected cpu or cuda.' >&2; exit 64;; esac
cd "$stage"
[ "$(sha256sum E465_STAGE.sha256 | cut -d ' ' -f 1)" = "$manifest_pin" ]
sha256sum -c E465_STAGE.sha256 >/dev/null
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
if [ "$device" = cuda ]; then
 [ -n "$gpu_match" ]
 exec "$python" -B bench_e465.py --profile full --device cuda --threads 4 --gpu-name-contains "$gpu_match" --output "$result"
fi
exec "$python" -B bench_e465.py --profile full --device cpu --threads 4 --output "$result"

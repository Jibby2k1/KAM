#!/usr/bin/env bash
#SBATCH --account=joel.harley
#SBATCH --partition=hpg-rtx6000
#SBATCH --gres=gpu:rtx_pro_6000:1
#SBATCH --job-name=kam-e218-lt-projection
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:08:00
set -euo pipefail
umask 077
[[ "$#" == 3 || "$#" == 4 ]] || { printf '%s\n' 'Expected stage, fresh output parent, expected manifest SHA, and optional N (1024 or 6144).'; exit 2; }
stage=$(cd "$1" && pwd)
parent=$(cd "$2" && pwd)
pin=$3
n=${4:-1024}
[[ "$n" == 1024 || "$n" == 6144 ]]
cd "$stage"
test "$(sha256sum E218_STAGE.sha256 | cut -d' ' -f1)" = "$pin"
sha256sum -c E218_STAGE.sha256 --quiet
run="$parent/projection-$n-${SLURM_JOB_ID:?}"
mkdir -m 700 "$run"
module load gcc/12.2.0
module load cuda/12.8.1
gcc_bin=$(command -v g++)
nvcc_bin=$(readlink -f "$(command -v nvcc)")
cuda_root=$(dirname "$(dirname "$nvcc_bin")")
cuda_lib="$cuda_root/targets/x86_64-linux/lib"
if [[ ! -e "$cuda_lib/libcublasLt.so" ]]; then
    cuda_lib="$cuda_root/lib64"
fi
test -e "$cuda_lib/libcublasLt.so"
test "$("$gcc_bin" -dumpfullversion)" = 12.2.0
"$nvcc_bin" --version | grep -F 'V12.8.93' >/dev/null
{
    module list
    "$gcc_bin" --version
    "$nvcc_bin" --version
    printf '%s\n' "$cuda_lib" "$pin"
} >"$run/build-environment.txt" 2>&1
"$gcc_bin" -std=c++17 -O2 -Wall -Wextra -Werror host_fixture.cpp -o "$run/host_fixture"
"$run/host_fixture" >"$run/verified-host-fixture.txt"
cmp HOST_FIXTURE_FNV64.txt "$run/verified-host-fixture.txt"
"$nvcc_bin" -ccbin "$gcc_bin" -std=c++17 -O3 --cudart shared -arch=sm_120 \
    -Xcompiler=-Wall,-Wextra projection_search.cu -L"$cuda_lib" -Xlinker -rpath -Xlinker "$cuda_lib" \
    -lcublasLt -o "$run/projection_search"
loader=/lib64/ld-linux-x86-64.so.2
LD_LIBRARY_PATH="$cuda_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$loader" --list "$run/projection_search" >"$run/linked-libraries.txt"
for library in libcublasLt.so.12 libcudart.so.12; do
    grep -F "$library => $cuda_lib/$library" "$run/linked-libraries.txt" >/dev/null
done
cat "$run/linked-libraries.txt" >>"$run/build-environment.txt"
cd "$run"
set +e
LD_LIBRARY_PATH="$cuda_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" timeout --kill-after=10s 310s ./projection_search "$n" > experiment.jsonl
runner_status=$?
python3 -B "$stage/verify_receipt.py" --receipt experiment.jsonl --output summary.json
verify_status=$?
set -e
printf 'runner_exit=%s\nverifier_exit=%s\n' "$runner_status" "$verify_status" > process-status.txt
if [[ "$runner_status" != 0 ]]; then exit "$runner_status"; fi
exit "$verify_status"

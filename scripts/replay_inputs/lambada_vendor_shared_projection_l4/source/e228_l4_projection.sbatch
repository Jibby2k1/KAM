#!/usr/bin/env bash
#SBATCH --account=uf-dsi
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --job-name=kam-e228-l4-lt-projection
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:08:00
set -euo pipefail
umask 077
[[ "$#" == 3 ]] || { printf '%s\n' 'Expected E228 stage, fresh output parent, and expected E228 manifest SHA.' >&2; exit 2; }
stage=$(cd "$1" && pwd)
parent=$(cd "$2" && pwd)
pin=$3
cd "$stage"
test "$(sha256sum E228_STAGE.sha256 | cut -d' ' -f1)" = "$pin"
sha256sum -c E228_STAGE.sha256 --quiet
sha256sum -c PRE_COMPUTE_E228.sha256 --quiet
run="$parent/e228-l4-1024-${SLURM_JOB_ID:?}"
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
    printf '%s\n' "$cuda_lib" "$pin" "compiled_arch=sm_89"
} >"$run/build-environment.txt" 2>&1
python3 -B "$stage/adapt_device.py" --ancestor "$stage/ancestor-e218" --output "$run/build-src"
cd "$run/build-src"
python3 -B fixture_receipt.py
"$gcc_bin" -std=c++17 -O2 -Wall -Wextra -Werror host_fixture.cpp -o "$run/host_fixture"
"$run/host_fixture" >"$run/verified-host-fixture.txt"
cmp HOST_FIXTURE_FNV64.txt "$run/verified-host-fixture.txt"
"$nvcc_bin" -ccbin "$gcc_bin" -std=c++17 -O3 --cudart shared -arch=sm_89 \
    -Xcompiler=-Wall,-Wextra projection_search.cu -L"$cuda_lib" -Xlinker -rpath -Xlinker "$cuda_lib" \
    -lcublasLt -o "$run/projection_search"
loader=$(LC_ALL=C readelf -lW "$run/projection_search" | sed -n 's/.*Requesting program interpreter: \([^]]*\)].*/\1/p')
test "$loader" = /lib64/ld-linux-x86-64.so.2
test -x "$loader"
libpath="$cuda_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
LD_LIBRARY_PATH="$libpath" "$loader" --list "$run/projection_search" >"$run/linked-libraries.txt"
for library in libcublasLt.so.12 libcudart.so.12; do
    selected=$(awk -v so="$library" '$1 == so && $2 == "=>" {print $3}' "$run/linked-libraries.txt")
    test "$selected" = "$cuda_lib/$library"
    test "$(readlink -f "$selected")" = "$(readlink -f "$cuda_lib/$library")"
    test -r "$selected"
done
printf '%s\n' "$loader" >>"$run/build-environment.txt"
cat "$run/linked-libraries.txt" >>"$run/build-environment.txt"
cd "$run"
set +e
LD_LIBRARY_PATH="$libpath" timeout --kill-after=10s 310s ./projection_search 1024 > experiment.jsonl
runner_status=$?
python3 -B "$run/build-src/verify_receipt.py" --receipt experiment.jsonl --output inherited-l4-summary.json
verify_status=$?
python3 -B "$stage/summarize_e228.py" --inherited-summary inherited-l4-summary.json --output summary.json
summary_status=$?
set -e
printf 'runner_exit=%s\nverifier_exit=%s\nsummary_exit=%s\n' "$runner_status" "$verify_status" "$summary_status" > process-status.txt
if [[ "$runner_status" != 0 ]]; then exit "$runner_status"; fi
if [[ "$verify_status" != 0 ]]; then exit "$verify_status"; fi
exit "$summary_status"

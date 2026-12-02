#!/usr/bin/env bash
# Owner-run on one allocated NVIDIA L4 with the CUDA 12.8.1 module.
set -euo pipefail
umask 077
test "$#" -eq 2
stage=$(cd "$(dirname "$0")" && pwd)
manifest=$1
out=$2
mkdir "$out"
out=$(cd "$out" && pwd)
phase=manifest
failure() {
    local status=$?
    if ((status == 0)) || [[ -f "$out/aggregate.json" ]]; then
        return
    fi
    python3 -B "$stage/process_stop_e342.py" "$phase" "$status" "$out"
}
trap failure EXIT
cd "$stage"
printf '%s  E342_STAGE.sha256\n' "$manifest" | sha256sum -c --quiet
sha256sum -c --quiet E342_STAGE.sha256

phase=registered_cuda_module
set +u
source /etc/profile.d/modules.sh 2>/dev/null || true
module load cuda/12.8.1
set -u
nvcc --version > "$out/nvcc.private.txt"
grep -q 'release 12\.8' "$out/nvcc.private.txt"
cuda_root=$(cd "$(dirname "$(readlink -f "$(command -v nvcc)")")/.." && pwd)
cupti_inc=
cupti_lib=
for loc in "$cuda_root/extras/CUPTI/include" "$cuda_root/targets/x86_64-linux/include" "$cuda_root/include"; do
    [[ ! -r "$loc/cupti.h" ]] || { cupti_inc=$loc; break; }
done
for loc in "$cuda_root/extras/CUPTI/lib64" "$cuda_root/targets/x86_64-linux/lib" "$cuda_root/lib64"; do
    [[ ! -r "$loc/libcupti.so" ]] || { cupti_lib=$loc; break; }
done
[[ -n "$cupti_inc" && -n "$cupti_lib" ]]
ulimit -f 8192

phase=compile_no_cupti
timeout 90s nvcc -std=c++17 -O2 -arch=sm_89 --cudart shared node_probe_e342.cu \
    -o "$out/control-probe" > "$out/compile_no_cupti.private.log" 2>&1
phase=compile_direct_cupti
timeout 90s nvcc -std=c++17 -O2 -arch=sm_89 --cudart shared -DE342_CUPTI \
    -I"$cupti_inc" -L"$cupti_lib" -Xlinker -rpath -Xlinker "$cupti_lib" \
    node_probe_e342.cu -lcupti -Xcompiler -pthread -o "$out/trace-probe" > "$out/compile_direct_cupti.private.log" 2>&1
phase=verify_linked_libraries
ldd "$out/control-probe" > "$out/control-libraries.private.txt"
ldd "$out/trace-probe" > "$out/trace-libraries.private.txt"
if grep -q 'libcupti' "$out/control-libraries.private.txt"; then exit 2; fi
grep -q 'libcupti.*=>' "$out/trace-libraries.private.txt"
if grep -q 'not found' "$out/"*-libraries.private.txt; then exit 2; fi

phase=no_cupti_control
timeout 45s "$out/control-probe" "$out/control.private.tsv" > "$out/no_cupti_control.private.log" 2>&1
phase=single_subscriber_direct
timeout 45s "$out/trace-probe" "$out/trace.private.tsv" > "$out/single_subscriber_direct.private.log" 2>&1
phase=independent_parse
python3 -B verify_e342.py --control "$out/control.private.tsv" --trace "$out/trace.private.tsv" --output "$out/aggregate.json"

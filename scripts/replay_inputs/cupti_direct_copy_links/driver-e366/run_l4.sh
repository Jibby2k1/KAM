#!/usr/bin/env bash
# Single L4 owner-run with one CUPTI subscriber per fresh process.
set -euo pipefail
umask 077
test "$#" -eq 2
stage=$(cd "$(dirname "$0")" && pwd)
manifest=$1
out=$2
mkdir "$out"
out=$(cd "$out" && pwd)
phase=stage_manifest
failure() {
    local status=$?
    if ((status == 0)) || [[ -f "$out/aggregate.json" ]]; then
        return
    fi
    python3 -B - "$phase" "$status" "$out" <<'PY'
from pathlib import Path
import sys
from verify_e366 import STUDY, save
phase, status, output = sys.argv[1:]
save(Path(output) / "aggregate.json", {
    "study": STUDY, "status": "registered-generated-gate-missed", "reason": "process-stop",
    "phase": phase, "exit_status": int(status), "generated_only": True,
    "raw_trace_exported": False, "prior_E342_E358_E365_dispositions_unchanged": True,
})
PY
}
cd "$stage"
trap failure EXIT
printf '%s  E366_STAGE.sha256\n' "$manifest" | sha256sum -c --quiet
sha256sum -c --quiet E366_STAGE.sha256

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
cuda_link=
for loc in "$cuda_root/extras/CUPTI/include" "$cuda_root/targets/x86_64-linux/include" "$cuda_root/include"; do
    [[ ! -r "$loc/cupti.h" ]] || { cupti_inc=$loc; break; }
done
for loc in "$cuda_root/extras/CUPTI/lib64" "$cuda_root/targets/x86_64-linux/lib" "$cuda_root/lib64"; do
    [[ ! -r "$loc/libcupti.so" ]] || { cupti_lib=$loc; break; }
done
for loc in "$cuda_root/targets/x86_64-linux/lib/stubs" "$cuda_root/lib64/stubs" "$cuda_root/lib/stubs"; do
    [[ ! -r "$loc/libcuda.so" ]] || { cuda_link=$loc; break; }
done
[[ -n "$cupti_inc" && -n "$cupti_lib" ]]
link_options=()
if [[ -n "$cuda_link" ]]; then link_options+=("-L$cuda_link"); fi

phase=local_generated_checks
timeout 20s python3 -B fixture_e366.py > "$out/parser-fixture.private.log" 2>&1
timeout 30s c++ -std=c++17 -Wall -Wextra -Werror -O2 host_fixture_e342.cpp -o "$out/host-fixture" \
    > "$out/compile-host.private.log" 2>&1
timeout 15s "$out/host-fixture" > "$out/host-fixture.private.log"
grep -q 'f9424ef0515b867c' "$out/host-fixture.private.log"
ulimit -f 8192

phase=compile_single_traced_executable
timeout 90s nvcc -std=c++17 -O2 -arch=sm_89 --cudart shared -DE366_CUPTI \
    -I"$cupti_inc" -L"$cupti_lib" -Xlinker -rpath -Xlinker "$cupti_lib" \
    node_probe_e366.cu "${link_options[@]}" -lcuda -lcupti -Xcompiler -pthread \
    -o "$out/trace-probe" > "$out/compile-cuda.private.log" 2>&1

phase=verify_linked_libraries
ldd "$out/trace-probe" > "$out/loader.private.txt"
grep -q 'libcupti.*=>' "$out/loader.private.txt"
grep -q 'libcuda\.so\.1.*=>' "$out/loader.private.txt"
if grep -qE 'not found|/stubs/libcuda' "$out/loader.private.txt"; then exit 2; fi

phase=runtime_copy_process
timeout 40s "$out/trace-probe" runtime "$out/runtime.private.tsv" > "$out/runtime.private.log" 2>&1
phase=driver_copy_process
timeout 40s "$out/trace-probe" driver "$out/driver.private.tsv" > "$out/driver.private.log" 2>&1
phase=independent_grade
python3 -B verify_e366.py --runtime "$out/runtime.private.tsv" --driver "$out/driver.private.tsv" \
    --output "$out/aggregate.json"

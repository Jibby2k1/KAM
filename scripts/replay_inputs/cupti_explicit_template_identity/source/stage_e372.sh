#!/usr/bin/env bash
# Owner-only. 'preflight' compiles host/device source without reserving or using a GPU.
set -euo pipefail
umask 077
test "$#" -ge 4
action=$1
manifest=$2
mode=$3
out=$4
case "$action" in preflight) test "$#" -eq 4 ;; physical) test "$#" -eq 6 ;; *) exit 2 ;; esac
case "$mode" in
    clone128) cuda_module=cuda/12.8.1; flags=() ;;
    fields134) cuda_module=cuda/13.4.0; flags=(-DE372_SOURCE_FIELDS) ;;
    *) exit 2 ;;
esac
stage=$(cd "$(dirname "$0")" && pwd)
mkdir "$out"
out=$(cd "$out" && pwd)
if [[ "$action" == physical ]]; then prior=$(readlink -f "$5"); prior_pin=$6; fi
cd "$stage"
phase=stage_manifest
failure() {
    local status=$?
    if ((status == 0)) || [[ -f "$out/aggregate.json" ]]; then return; fi
    python3 -B - "$phase" "$status" "$out" "$mode" "$action" <<'PY'
from pathlib import Path
import sys
from verify_e366 import save
from verify_e372 import STUDY
phase, status, output, mode, action = sys.argv[1:]
save(Path(output) / "aggregate.json", {
    "study": STUDY, "status": "registered-source-node-stop", "reason": "process-stop",
    "phase": phase, "protocol_mode": mode, "operation": action, "exit_status": int(status),
    "generated_only": True, "raw_trace_exported": False, "prior_E342_E358_E365_E366_unchanged": True,
})
PY
}
trap failure EXIT
printf '%s  E372_STAGE.sha256\n' "$manifest" | sha256sum -c --quiet
sha256sum -c --quiet E372_STAGE.sha256

phase=registered_cuda_toolkit_module
set +u
source /etc/profile.d/modules.sh 2>/dev/null || true
module load "$cuda_module"
set -u
nvcc --version > "$out/nvcc.private.txt"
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

phase=typed_header_and_library_inventory
python3 -B inspect_toolchain_e372.py --mode "$mode" --root "$cuda_root" --include "$cupti_inc" \
    --library "$cupti_lib/libcupti.so" --version "$out/nvcc.private.txt" --output "$out/toolchain.safe.json"
phase=generated_cpu_checks
timeout 15s python3 -B fixture_e372.py > "$out/parser-fixture.private.log" 2>&1
timeout 30s c++ -std=c++17 -Wall -Wextra -Werror -O2 host_fixture_e342.cpp \
    -o "$out/host-fixture" > "$out/compile-host.private.log" 2>&1
timeout 15s "$out/host-fixture" > "$out/host-fixture.private.log"
grep -q '^f9424ef0515b867c$' "$out/host-fixture.private.log"
# The compile-only step runs on CPU. The traced executable is launched only in the physical branch.
if [[ "$action" == preflight ]]; then
    phase=source_compile_without_gpu
    timeout 90s nvcc -std=c++17 -O2 -arch=sm_89 --cudart shared -DE372_CUPTI "${flags[@]}" \
        -I"$cupti_inc" -Xcompiler -pthread -c node_probe_e372.cu \
        -o "$out/trace-probe.private.o" > "$out/compile-cuda.private.log" 2>&1
    python3 -B - "$out" "$mode" "$manifest" <<'PY'
from hashlib import sha256
from pathlib import Path
import sys
from verify_e366 import save
from verify_e372 import STUDY
folder, mode, manifest = sys.argv[1:]
out = Path(folder)
save(out / "aggregate.json", {"study": STUDY, "status": "cpu-source-admission-passed", "mode": mode,
    "manifest_sha256": manifest, "toolchain_inventory_sha256": sha256((out / "toolchain.safe.json").read_bytes()).hexdigest(),
    "host_endpoint_exact": True, "native_source_compiled": True, "gpu_used": False})
PY
    exit 0
fi

phase=prior_cpu_source_admission
python3 -B - "$prior" "$prior_pin" "$out" "$mode" "$manifest" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys
from verify_e342 import require
from verify_e372 import STUDY
filename, prior_pin, folder, mode, manifest = sys.argv[1:]
with Path(filename).open("rb") as source:
    raw = source.read(4097)
require(0 < len(raw) <= 4096 and sha256(raw).hexdigest() == prior_pin, "preflight-sha256")
data = json.loads(raw)
inventory = Path(folder) / "toolchain.safe.json"
require(data == {"study": STUDY, "status": "cpu-source-admission-passed", "mode": mode,
    "manifest_sha256": manifest, "toolchain_inventory_sha256": sha256(inventory.read_bytes()).hexdigest(),
    "host_endpoint_exact": True, "native_source_compiled": True, "gpu_used": False}, "preflight-metadata mismatch")
PY
ulimit -f 8192
phase=link_pinned_tracer
timeout 90s nvcc -std=c++17 -O2 -arch=sm_89 --cudart shared -DE372_CUPTI "${flags[@]}" \
    -I"$cupti_inc" -L"$cupti_lib" -Xlinker -rpath -Xlinker "$cupti_lib" \
    node_probe_e372.cu "${link_options[@]}" -lcuda -lcupti -Xcompiler -pthread \
    -o "$out/trace-probe" > "$out/compile-cuda.private.log" 2>&1

phase=verify_linked_libraries
ldd "$out/trace-probe" > "$out/loader.private.txt"
grep -q 'libcuda\.so\.1.*=>' "$out/loader.private.txt"
if grep -qE 'not found|/stubs/libcuda' "$out/loader.private.txt"; then exit 2; fi
loaded_cupti=$(awk '/libcupti.*=>/ {print $3}' "$out/loader.private.txt")
[[ "$(realpath "$loaded_cupti")" == "$(realpath "$cupti_lib/libcupti.so")" ]]

phase=generated_single_process
timeout 40s "$out/trace-probe" "$out/trace.private.tsv" > "$out/trace.private.log" 2>&1
phase=independent_grade
python3 -B verify_e372.py --mode "$mode" --trace "$out/trace.private.tsv" --output "$out/aggregate.json"

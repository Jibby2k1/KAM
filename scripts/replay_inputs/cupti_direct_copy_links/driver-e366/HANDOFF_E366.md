# E366 generated CUDA canary handoff

Run the package on one already reserved NVIDIA L4 using the original CUDA 12.8.1 module. Use one Slurm task and one CUDA-visible GPU, with a six-minute allocation ceiling. The two fresh traced processes run in sequence. Standard caps are 90 seconds for CUDA compilation and 40 seconds per traced process. This run has no data inputs.

```bash
sha256sum -c E366_STAGE.sha256
bash run_l4.sh "$e366_manifest_sha" "$fresh_private_output"
```

The first process runs the native CUDA Runtime D2D API. The second runs the explicit CUDA Driver D2D API. Both use the same instrumented executable and original generated two-node graph. The stage resolves the driver installation with the CUDA toolkit's link-time stub when available and rejects any stub library resolved at runtime. The endpoint checks run against both the exact host fixture and independent Python arithmetic.

Only `aggregate.json` can leave owner custody. Both generated trace files, CUDA loader environment, compilation and runtime logs remain in the private output directory. A build or process stop records the phase and exit status. The verifier reports independent callback, driver/runtime activity, exact D2D and graph census, order, and scoped gate outcomes. No numeric IDs, timestamps or filenames from traces appear in the aggregate.

The frozen original E342 stage manifest SHA-256 is `47a1eafe244b2bd8437a6a03e5636fe3e41516f255c6e2e280b6ec5950f8a0ac`. The original `node_probe_e342.cu` is `0f012d47f7dfa5fe959a41351efb2464ca2f61aad6b14e1e7f75e776f19ba0d7`. E366 copies the original host and arithmetic files, and reuses only the E342 parsing helpers for shape, exact arithmetic and bounded integer fields. The new reduction uses E366's typed driver linkage. The original E342, E358 and E365 scopes remain closed.

Local verification covered the inherited C++ host oracle with warnings as errors, three generated contrast controls, 17 structural mutations, duplicate callback and explicit-name controls, the owner-only CLI aggregate, and shell syntax. Native compilation against the installed CUDA and CUPTI headers remains the first physical gate, since the local workstation has no CUDA compiler or device.

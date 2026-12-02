# E218 · Standalone cuBLASLt projection search

The staged experiment uses only deterministic BF16 fixture arrays constructed at startup. There are three ways to lay out the same 160 live rows. Compact M160 keeps them contiguous. Wide-prefix M256 changes the matrix height and keeps their row indices. Wide-shifted M256 relocates four groups while holding width fixed. The program compares every live BF16 output bit after applying the same published crop, across three seeds and three repeats. The fixed workspace is 32 MiB.

The candidate list is the exact configured opaque-descriptor union from 24 heuristic results requested separately at each M. Independent rank-one defaults are logged separately. On both shapes, each shared descriptor must pass AlgoCheck, an actual launch, and exact fidelity. CUDA event timing uses the first exact descriptor in frozen enumeration order and the two independent vendor defaults. A valid result may be zero compatible or zero exact configurations. The terminal summary separates that result from compile, launcher or CUDA technical stops. Internal vendor dispatch remains shape-dependent and unobserved here. Timing covers this isolated GEMM scope.

Host qualification built and ran the C++ fixture with warnings as errors. It checked BF16 ties, signed zero, seed fingerprints, fixed crops, exact integer numerics and deliberate corruption for both N values. The synthetic JSONL verifier checked positive, zero, one-shape, refused launch, parity miss, correct timing, technical stop, and tamper cases. The CUDA translation unit also passed a local host-language syntax check against temporary declarations matching the documented interface. Actual compilation against NVIDIA's headers and every GPU result remain pending. This stage used no HPG, model checkpoint or native inputs.

## Compute handoff

Extract the source-only archive into a fresh directory. Verify E218_STAGE.sha256. The job uses one Joel RTX PRO 6000, GCC 12.2.0 and the official CUDA 12.8.1 module. It checks the pinned nvcc version, recompiles and verifies the host fixtures, records the actual linked cuBLASLt library, and uses a 300-second internal deadline plus a 310-second external watchdog inside the eight-minute allocation. Set the requested output parent to a fresh authorized directory.

```bash
manifest=$(sha256sum "$stage/E218_STAGE.sha256" | cut -d' ' -f1)
sbatch "$stage/e218_projection.sbatch" "$stage" "$fresh_parent" "$manifest"
```

The default runs primary N1024. A separately authorized optional argument of 6144 runs the independent secondary width. The fresh output directory contains experiment.jsonl, summary.json, process-status.txt, and inspected module/build metadata. A complete zero-configuration result exits zero. A technical stop or unreadable partial receipt fails the job. No other job or file is needed.

[NVIDIA AlgoCheck and real-launch scope](https://docs.nvidia.com/cuda/archive/12.8.1/cublas/index.html#cublasltmatmulalgocheck) · [CUDA 12.8.1 release settings](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-toolkit-release-notes/#cuda-toolkit-major-component-versions)

# E228 · NVIDIA L4 device replication staged

The E218 RTX reference completed with three exact shared configurations out of six launches accepted on both shapes. Its selected configuration had a 1.400686× paired wide-prefix/compact ratio, with compact faster in all 12 blocks. The independently chosen default pair did not qualify for timing. The exact reference receipt and 12-file loader-repair source closure are included. [RTX reference](e218-rtx-reference.json)

The E228 derivative changes only the live device guard, the corresponding receipt guard, and generated receipt device metadata. The BF16 host inputs and calculation, row relocation, event timing and search order are inherited byte for byte. Local replay checked the original 27-launch receipt logic, host fingerprints, wrong-identity stops, bounded absence, and the separate width and practical default-cost decisions. Official CUDA compilation and live L4 measurements remain pending. No native examples, checkpoints or HPG resources were accessed.

The batch wrapper uses one UF DSI L4 on hpg-turin, CUDA 12.8.1, GCC 12.2.0, and compile target sm_89. It verifies the ELF-predeclared glibc interpreter and uses that interpreter directly to confirm both selected CUDA libraries. The reader then checks exact live L4 name, capability 8.9 and library versions before measurement. The run uses primary N1024 only.

```bash
sha256sum -c E228_STAGE.sha256
sha256sum -c PRE_COMPUTE_E228.sha256
manifest=$(sha256sum E228_STAGE.sha256 | cut -d' ' -f1)
sbatch "$stage/e228_l4_projection.sbatch" "$stage" "$fresh_output_parent" "$manifest"
```

Use a fresh output parent. The final output includes original event rows, the L4 historical-schema verifier summary, its E228 decision wrapper, and the compile and direct-loader receipts. The width-only gate requires paired median ≥1.10× and at least 9/12 faster blocks. Independent default comparisons are available only when their original control passes. The lower practical floor for shared compact versus default compact is 0.95×. A valid zero exact result and a technical stop remain distinct.

An L4 pass extends the exact scoped result to a second hardware stack with its own descriptor search. It leaves cross-device bit equality, algorithm portability, kernel identity and end-to-end performance untested. Drivers and operating conditions remain potential contributors to differences in timings. [Frozen analysis](PROTOCOL_E228.md) · [NVIDIA L4 capability](https://developer.nvidia.com/cuda/gpus) · [cuBLASLt descriptor API](https://docs.nvidia.com/cuda/archive/12.8.1/cublas/index.html#cublasltmatmulalgocheck)

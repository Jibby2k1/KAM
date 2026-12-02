# Separate key rounding from local predictive curvature

On the same first 16 article windows and 16 query sites per article as the preceding development probe, replay the final first-layer checkpoint for each of three seeds. Capture the native BF16 query, key and value at layer zero. Widen that common base to FP32, carry over the original directions, and differentiate the FP32 math model directly with respect to the key perturbation. Compare the subject model's native BF16 Flash path against two lanes sharing that widened anchor. The two FP32 lanes differ only in whether the perturbed key endpoints are rounded to BF16 before widening.

| Centered Fisher for the shaping direction | 0.05 rad | 0.025 rad |
| --- | ---: | ---: |
| Direct FP32 JVP at zero | 0.009046 | 0.009046 |
| Unrounded endpoints, FP32 model | 0.009074 | 0.009053 |
| Rounded endpoints, FP32 model | 0.009077 | 0.009364 |
| Native BF16 Flash model | 0.018090 | 0.036212 |

Both FP32 controls meet the registered 20% two-radius Fisher criterion for all three seeds and both directions. Native BF16 misses in all six comparisons. The symmetric KL curvature classifier gives the same disposition. For shaping at radius 0.025, the native scaled even midpoint term is **0.07574**, compared with **0.0000385** when rounding the keys in the FP32 model. The audit separately reports the even and odd quadratic terms and the higher-order KL remainder. In the 0.025 FP32 rounded comparison, curvature remains near the direct derivative with the same rounded key endpoint bits used by the native path.

These comparisons localize the large discrepancy beyond key rounding alone on the shared reference coordinates. The native/FP32 comparison changes residual arithmetic, attention backend and downstream quantization together. The result gives a controlled reason to use direct FP32 derivatives when a local predictive Fisher is needed, with native finite-angle quantities measured separately. It concerns the three fixed checkpoints on the reused development subset.

**HPG receipt.** UF DSI L4 job `53769045` completed in **9 seconds**, exit `0:0`. The generated admission passed and the application took **4.96 seconds**. [Full aggregate](aggregate.json) · [L4 generated admission](generated-admission.json) · [Protocol and numerical isolation](source/PROTOCOL.md) · [Checksums](SHA256SUMS)

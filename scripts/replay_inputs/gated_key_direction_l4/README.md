# Generated training readiness for a zero-initialized key gate

The 10,000,128-parameter identity decoder and both 10,000,131-parameter treatments used the same generated 16-by-128 byte batches on one HiPerGator NVIDIA L4, with PyTorch 2.8.0, CUDA 12.8, BF16 autocast and Flash SDPA. Both treatments reproduced stock logits, loss, projected queries, keys and values, including signed-zero key bits at initialization. All 34 original gradient tensors also matched bit for bit in each treatment. The three added scalars had finite nonzero gradients at both initialization and the frozen active settings. Future-suffix mutations preserved causality.

With active direction gates, the maximum relative norm error was **0.174%** and the median orthogonal key fraction varied from **9.65% to 17.61%** over the three layers. Active temperature gates preserved near-collinearity, with at most **0.252%** orthogonal fraction. Their maximum relative scale error was **0.173%**. The two treatments therefore passed different geometry checks while starting from the same model output.

| Arm | Median synchronized wall time / update | Median forward and backward / update | Wall overhead versus identity |
| --- | ---: | ---: | ---: |
| Identity | 9.330 ms | 5.945 ms | — |
| Direction | 10.582 ms | 7.181 ms | +13.42% |
| Temperature | 9.742 ms | 6.334 ms | +4.41% |

Six rotated 24-update blocks per arm include eager AdamW and clipping. The comparison uses resident generated batches. Peak allocator use was **808,744,960 bytes allocated** and **872,415,232 bytes reserved** across the combined run. The qualification establishes exact initialization at the tested shape and a measurable compute cost for active training. Learning quality and transfer require separate matched fits.

**HPG receipt.** UF DSI L4 job `53765879` completed in 15 seconds with exit code `0:0`. The application took **6.73 seconds**. [Aggregate and raw block means](aggregate.json) · [GPU protocol](source/GPU_PROTOCOL_E251.md) · [Execution handoff](source/GPU_HANDOFF_E251.md) · [Checksums](PACKAGE.sha256)

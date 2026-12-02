# Preserve the update while accelerating expert value gradients

The tested K1 backward rule replaces two PyTorch generic indexed accumulations with an explicit ordered floating-point fold. It keeps the native forward gather, stably groups the same route IDs, and accumulates each support's gradients in their original flattened order. Triton keeps sums in registers and writes the final feature vector once. The exact scope includes 32 support rows, four selected entries per token, 48 FP32 value features, contiguous admitted inputs, and gradients of first order. BF16 autocast uses FP32 master values and gradients in this workload.

On an NVIDIA L4, both seeds, both context widths and both arithmetic modes pass **all eight** strict training checks. The candidate reproduces stock K1 exactly for logits, loss, ordered route IDs, weights, every parameter gradient, model state, and AdamW slots. Five stock repeats and an independent serial CPU oracle agree in each isolated collision case. The fixtures check signed zero, smallest-subnormal survival and an order-sensitive cancellation. Each training run compares 19 eager updates, 16 graph updates and five synchronized 32-update timing blocks with state checks at every block endpoint. All results use generated input.

| Context width | FP32 graph update wall savings across two seeds | BF16-autocast graph update wall savings across two seeds |
| --- | ---: | ---: |
| 48 | 34.64–39.41% | 34.06–38.33% |
| 80 | 39.33–42.36% | 41.76–43.95% |

The paired synchronized clock includes input staging. The isolated complete forward and backward operator, including sort and boundary setup, saves **35.40%** at diverse routes and **72.35–78.06%** over three higher-collision layouts. Profiling observes the generic stock kernel and the new fold in their expected branches for all four layouts. Peak allocator use is **741,087,744 bytes allocated** and **979,369,984 reserved**. A separate longer trajectory is reserved to measure the remaining speed difference from widened dot.

**HPG receipt.** UF DSI L4 job `53768159` completed in **31 seconds**, exit `0:0`. Its local application took **25.92 seconds** with PyTorch 2.8.0, CUDA 12.8 and Triton 3.4.0. The sealed source archive includes all 159 inherited source bytes and fresh candidate components. [Full aggregate](aggregate.json) · [Frozen protocol](PROSPECTIVE_E258.md) · [HPG and CPU replay](STAGE_HANDOFF_E258.md) · [Exact source archive](source-stage.tar.gz) · [Checksums](SHA256SUMS)

## RTX PRO 6000 replication

The same seeds, shapes, CUDA graph replays and exact outcome tests pass all eight cells on the RTX PRO 6000 Blackwell Server Edition. Only the exact GPU admission and study name differ. Paired graph update wall savings are **38.18–43.53%** at width 48 and **48.74–52.45%** at width 80. For the first BF16-autocast seed at width 80, p50 falls from **4.170 to 1.982 ms/update**. The isolated operator saves **24.85%** at diverse routes and **69.24–75.76%** in the higher-collision layouts, and the same kernel attribution passes. Joel job `53768698` completes in **27 seconds**, exit `0:0`. [Exact RTX aggregate and paired blocks](rtx-aggregate.json) · [Device replication lock](rtx-stage/PROTOCOL_E263.md)

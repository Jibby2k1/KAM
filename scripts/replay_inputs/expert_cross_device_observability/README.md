# Exact optimizer timing with a CUDA graph profiling stop

Fresh profiler-free clocks reproduce the within-KAM timing improvement and the remaining widened-dot gap. The runs use the complete optimizer with input and label staging, graph replay and synchronization. Each device uses its own untouched stock reference. Both matched seeds at both widths pass the original audits for logits, routes, gradients, parameters, and AdamW state.

| Device | Composed wall-time reduction versus stable KAM | Composed wall-time overhead versus widened dot |
| --- | ---: | ---: |
| NVIDIA L4 | 11.75–16.48% | 21.31–24.25% |
| RTX PRO 6000 | 23.51–27.91% | 29.70–39.57% |

The clean clock uses twelve rotated 64-update blocks with the original registered audit schedule. Report these ranges over fixed seeds and widths. Both widths take less time than stable KAM in all four cells on each device. The aggregate keeps the original and fresh clocks separate, including CUDA-event time, paired per-block differences and p95 block ratios. [Clean aggregate](aggregate.json) · [Original L4 timing](../expert_combined_optimizer_graph/README.md) · [Original RTX timing](../expert_combined_optimizer_rtx/README.md)

## Where the tracing stopped

Each physical same-symbol fixture links two kernels to all eight graph launches. On both devices the bundled Kineto export yields zero graph-node IDs and zero linked staging-copy events in that fixture. It cannot tell the two known different grids apart by source site. Real generated trainer canaries also show missing links or per-replay kernel count drift. At width 48 on RTX, instrumenting the window changes the composed/reference CUDA-event ratios by **5.22%** versus widened dot and **6.75%** versus stable KAM, over the 5% control. No matched per-family durations are released. A separate node-level tracing study would need to pass source mapping and a fresh overhead gate before attribution.

Corrected canary jobs `53795690` and `53795691` seal the native, detached clock and profiling decisions. Clean timing jobs `53796381_0–1` (L4) and `53796382_0–1` (RTX) finish in 37–46 seconds. The first launcher passed an extra argument and was corrected before usable canaries. No trainer source, protocol or benchmark tape changed. [Frozen protocol](PROSPECTIVE_E318.md) · [Source and admission details](STAGE_HANDOFF_E318.md)

Run `bash replay.sh` to verify the source archive and recalculate released clocks with the original independent collector. The attached [L4](receipts/l4-canary-v2/profile-canary/aggregate.json) and [RTX](receipts/rtx-canary-v2/profile-canary/aggregate.json) profiling aggregates and their terminal files contain generated trace statistics. Raw traces and training tensors are excluded.

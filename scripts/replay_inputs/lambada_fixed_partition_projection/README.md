# E210 · Parallel fixed partitions with an ordered final reduction

A Triton projection adds four fixed FP32 partitions and emits BF16 after a fixed ordered epilogue. The exact E207 fused path and the vendor stock path run in the same rotated CUDA-event measurement. Both fixed implementations preserve bitwise layout agreement across all **27** generated checkpoint/seed/view cases. Their maximum deviation from rounded FP32 remains within **0.0625**.

| Layer-0 Q/K/V projection on RTX PRO 6000 | Compact width 40 | Original width 64 |
| --- | ---: | ---: |
| Stock three projections | 60.15–60.58 µs | 65.47–65.67 µs |
| Single fixed fused reduction | 88.90–89.03 µs | 147.87–148.20 µs |
| Four fixed partitions and ordered epilogue | 101.48–101.65 µs | 142.12–142.27 µs |

The four-part variant reduces original-width time versus the previous fixed kernel and takes longer at the compact width. Its isolated timing gate fails against the stock path. FP32 partials allocate **15 MiB** on the compact layout and **24 MiB** at the original width. CUDA intervals exclude one-time source setup and include both projection kernels. No native model input or full-reader timing is admitted. [Locked task and measurements](overlay/FIXED_PARTITION_PROTOCOL.md) · [Terminal receipt](receipts/terminal.json)

The first job stopped at a tiny exact-integer check. An independent generated job found zero numerical differences and only one sign bit on a zero. The repaired run allows that exact one-point exception in the reference comparison and retains strict raw checks across all model-weight carriers. HPG jobs **53748552**, **53749054** and **53749470** finish in **0:08**, **0:06** and **1:01**. [Signed-zero scope and receipts](overlay/CANARY_REPAIR_E210.md) · [Scheduler](receipts/slurm-accounting.txt)

The [replay instructions](overlay/REPLAY_E210.md) use the original [E192 source](../lambada_projection_shape_audit/README.md), [E207 overlay](../lambada_fixed_order_projection/README.md) and this overlay. Authenticate the signed files and run `python3 -B verify_public.py` for scope, parity, timing and memory checks without opening a model.

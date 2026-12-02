# Exact expert training over 1,024 graph updates

Three new seeds train four generated mixed-task lanes on the same labeled tape and L4 within each seed and context width. Three K1 lanes use 69,490 parameters and compare the original operator, a separate original repeat, and the fixed-order backward. Widened dot uses 69,380 parameters and supplies a same-node time reference. Each lane has BF16 autocast with FP32 master weights and AdamW state. Every graph lane runs 1,024 updates, or 65,536 supervised examples at batch 64.

All six seed-by-width cells preserve the inspected K1 logits, ordered routes, route weights, original gradients, parameters, buffers and AdamW state bit for bit. The tests cover three initial eager steps, each of the first 16 graph updates, and each of the 12 timed block endpoints. Timing covers twelve paired blocks of 84 graph updates with token and label copies included. The early per-step checks and the later block checks have different temporal resolution.

| Context width | Fixed-order K1 wall savings versus stock K1 | Median fixed K1 versus widened dot wall time | Median per-seed p50 stock K1 / fixed K1 / widened dot |
| --- | ---: | ---: | ---: |
| 48 | 26.92–32.84% | 1.439× | 2.664 / 1.888 / 1.312 ms |
| 80 | 35.52–41.79% | 1.384× | 4.337 / 2.650 / 1.914 ms |

All cells pass the registered **10%** saving criterion versus stock. The optimizer improvement leaves the fixed K1 path **38–44% slower** than widened dot under the matched graph workload. These results describe generated exact runs. Quality transfer and production training throughput have their own protocols.

![Graph update time for stock K1, fixed-order K1 and widened dot at 48 and 80 tokens. Fixed-order K1 is faster than stock K1 and slower than widened dot at both widths.](../../../docs/research/figures/expert-fixed-order-training-time.png)

**HPG receipts.** UF DSI L4 array `53769680` completes its three seeds in **31 / 28 / 30 seconds**, with exit `0:0`. The independent CPU audit running on HPG in job `53770176` takes **8 seconds** and gives the same aggregate SHA-256 as the separate local CPU replay. [Full exact and timing summary](aggregate.json) · [Prospective protocol](source/PROSPECTIVE_E265.md) · [Exact HPG source archive](source-stage.tar.gz) · [Plot source](plot_timing.py) · [Checksums](SHA256SUMS)

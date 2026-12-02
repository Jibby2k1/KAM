# Reproduce the exact composed optimizer on RTX PRO 6000

This replication keeps the same complete two-layer decoder, objective, generated tapes, two seed identities, context widths, batch 64, BF16 autocast and update schedule as the L4 test. The source calls the original E306 implementation and changes the expected GPU identity. The original stock lane, repeated stock, and native-adjoint observer serve as references on each device. All **31** points in each seed-width cell preserve the inspected logits, routes, gradients, parameters and AdamW state on RTX.

| Width | Stable KAM | Tiled both | Indexed final | Combined | Widened dot |
| --- | ---: | ---: | ---: | ---: | ---: |
| 48 | 1.503–1.550 | 1.271–1.307 | 1.269–1.285 | **1.157–1.167** | 0.879–0.887 |
| 80 | 1.892–1.921 | 1.647–1.664 | 1.495–1.509 | **1.381–1.397** | 0.999–1.006 |

Values are ranges of the two seed medians in wall milliseconds per complete update. The combined path saves **22.98–27.30%** versus stable int64 and **48.72–63.48%** versus stock KAM. At width 48, it saves **8.77–9.19%** versus indexed alone and at width 80 it saves **7.42–7.60%**. Both widths meet the practical savings and p95 gates across the three registered KAM comparators. The maximum p95 ratio versus indexed is **0.9211**. Whole-test peak reserved allocation is **930 MiB**.

The combined path takes **30.4–39.7%** longer than widened dot on RTX, compared with **21.2–24.3%** on L4. Both workloads run faster in absolute time on RTX. Widened dot gains more than the composed bank, widening the relative gap. The ±5% equivalence gate against dot remains closed. Bit agreement refers to comparisons against each device's stock path. Cross-device bit equality remains unmeasured.

The Joel Harley RTX canary `53790437` completed in **13 s**. The two timing slots `53791180` completed in **36 and 38 s**. The [comparative verifier](verified-e310.json) rebuilds the original L4 result from its pinned receipts and independently verifies the same four RTX timing cells. [Source-only archive](source-stage.tar.gz) · [Exact replay](STAGE_HANDOFF_E310.md) · [L4 comparison](../expert_combined_optimizer_graph/README.md) · [Checksums](SHA256SUMS)

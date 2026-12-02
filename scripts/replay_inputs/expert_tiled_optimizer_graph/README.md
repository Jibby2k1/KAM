# Tiled route packing in the complete optimizer

Replace the two expert-value adjoints with the earlier [stable tiled route pack](../expert_tiled_route_packing/README.md). Keep the original forward, FP32 addition order and fused AdamW update. Compare against stock, the prior stable int64 fold and widened dot on the same resident generated B64 tapes. The two seed widths are ordered oppositely.

Both seeds at both widths retain exact agreement at every audited optimizer point. The comparison includes three eager updates, the first 16 individual graph updates and eight measured-block endpoints. It compares every original logit, loss, route ID and weight, gradient, parameter, buffer and AdamW step and moment. Each arm executes **1,024** graph updates per width and seed, with **1,008** inside synchronized timers. The clocks include input staging and optimizer work.

| Width | Stock p50 across seeds | Stable int64 p50 | Tiled p50 | Widened dot p50 | Tiled savings vs. stable int64 | Tiled savings vs. stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 48 | 2.703–2.861 | 1.904–1.926 | 1.709–1.734 | 1.309–1.310 | 9.93–10.28% | 36.76–39.31% |
| 80 | 4.504–4.608 | 2.672–2.694 | 2.506–2.543 | 1.930–1.933 | 5.65–6.22% | 44.38–44.88% |

The p50 ranges show wall milliseconds per update. Savings use median paired block ratios. The largest p95 block-mean ratio against stable int64 is **0.941**. Width 48 misses the two-seed 10% endpoint in the seed at 9.93%, and width 80 misses in both seeds. Tiled training still takes **30.4–32.4%** more paired median wall time than widened dot and misses ±5% equivalence. Whole-width allocator peaks span **196.3–305.5 MiB allocated** and **392–660 MiB reserved** across the five simultaneous lane graphs and common tapes. Incremental capture allocation is outside this study.

UF DSI L4 canary `53783424` completes in **11 s** and verifies 12 unsupported-case fallbacks. Both timing array slots `53785866` complete in **37 s** apiece. The internal sandbox first extracted the archive under an extra directory. Rechecking its existing manifest there corrected the path before the first submission. The canary briefly waited under UF SPS and ran under UF DSI on the same device family. [Matched clock receipt](verified-e294.json) · [Frozen experiment](PROSPECTIVE_E294.md) · [Pinned source stage](source-stage.tar.gz) · [Replay commands](STAGE_HANDOFF_E294.md) · [Checksums](SHA256SUMS)

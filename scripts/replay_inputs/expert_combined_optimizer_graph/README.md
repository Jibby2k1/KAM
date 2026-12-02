# Compose exact tiled routing with indexed final-position gradients

The two-layer KAM benchmark uses one final-token target per sequence. The composition keeps the first-bank tiled route pack and uses the indexed ordered fold at the final bank. Forward values and route ordering match stock. A separate unmodified graph finds exact zero magnitude at omitted final-bank positions and nonzero contributions from those positions at the earlier bank. This guard depends on the actual bank site, row-separable suffix and objective. [Lean objective-support proof](../expert_terminal_dependency_lean/README.md)

The experiment tests two paired L4 seeds, batch 64, BF16 autocast, and widths 48 and 80. Every seed-width cell keeps all inspected logits, routes, gradients, parameters and AdamW state exactly equal at **31** audited points. The timed part contains **768 updates** per lane, with input and label copies and the complete optimizer step inside each timing block. The repeated stock and native observer lanes are untimed.

| Width | Stock KAM | Stable ordered | Tiled both | Indexed final | Combined | Widened dot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 48 | 2.746–2.947 | 1.904–1.951 | 1.719–1.748 | 1.698–1.723 | **1.613–1.626** | 1.309–1.309 |
| 80 | 4.350–4.686 | 2.618–2.694 | 2.457–2.539 | 2.338–2.408 | **2.259–2.324** | 1.862–1.918 |

Values are ranges of the two seed medians in wall milliseconds per update. The composition saves **13.71–16.64%** versus the stable baseline and **41.26–50.40%** versus stock KAM. Both seeds clear the 12% stable and 5% tiled gates at both widths. The gain over indexed alone is **5.03–5.64% at 48** and **3.36–3.49% at 80**, so the full composition gate closes. The worst relative p95 is **0.9603** versus indexed, **0.9291** versus tiled and **0.8549** versus stable. Combined KAM remains **21.2–24.3% slower than widened dot**, and the 5% equivalence gate fails. Whole-width reserved memory across all eight captures reaches **932 MiB**. The scope is this fixed terminal objective and L4 precision regime.

![Full optimizer wall timing by path and width](../../../docs/demo/media/exact-optimizer-timing.png)

UF DSI L4 canary `53787828` completed in **12 s**. Timing array `53788087` completed its slots in **45 and 46 s**. The [independent readout](verified-e306.json) verifies matched tape, exactness, eligibility, all clock arithmetic and separate gate decisions. The [frozen protocol](PROSPECTIVE_E306.md), [source-only archive](source-stage.tar.gz), [replay instructions](STAGE_HANDOFF_E306.md), [plot source](plot_timing.py) and [checksums](SHA256SUMS) accompany the safe receipts.

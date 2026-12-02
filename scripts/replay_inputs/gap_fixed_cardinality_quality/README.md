# GAP serving at fixed physical batch size

In the same **384-title** GAP evaluation, keep the historical width and physical batch cardinality of every scored row. Regroup rows into either one deterministic hashed presentation or two mirrored presentations per request. The same three frozen checkpoints run on a HiPerGator NVIDIA RTX PRO 6000. The adapter pair uses the single registered seed 731201.

Changing peers for **752/768** historical views preserves every logit bit. All 768 regrouped views, 384 one-view scores, 768 mirrored scores, and all focal scores in seven timed repeats are exact against their historical views. Matched work uses **51** one-view launches with 16 filler views and **97** mirrored launches. The timed policy uses its original logits and output assembly. The CPU separately grades both these outputs and the one-view scores after applying the earlier frozen label-free offset.

| Fixed checkpoint | Mirrored correct /384 | Raw hashed correct /384 | Calibrated hashed correct /384 | Calibrated minus mirrored, paired 90% interval | Throughput, mirrored → timed hashed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Untouched Llama | 314 | 283 | 299 | −3.91 pp [−7.03, −0.78] | 50.19 → 95.55 req/s |
| KAM | 314 | 273 | 294 | −5.21 pp [−8.33, −2.34] | 49.79 → 94.82 req/s |
| Dot | 315 | 247 | 301 | −3.65 pp [−6.77, −0.78] | 49.88 → 94.94 req/s |

All three pass the **25%** saturated-throughput gate, with observed lifts of **90.45–90.49%**. All miss the registered **±5-point** equivalence gate for the calibrated hashed policy. Calibrated one-view minus mirrored binary NLL is **+0.07005 / +0.05809 / +0.03202** nats in table order. Each paired 95% interval excludes zero. The result distinguishes exact logit execution for each chosen presentation from quality lost when dropping the opposite presentation. Timing covers ready, pretokenized saturated sweeps and excludes calibrated arithmetic and singleton response latency.

The original GAP study used a different fixed balanced assignment and showed larger corrected one-view accuracy. The present CPU grade independently reproduces that original report before scoring the E248 assignment. The difference motivates a retrospective assignment-sensitivity check before testing any new single-view policy on a fresh split.

**HPG receipts.** Joel RTX array `53764820` arms completed in **2:35 / 2:19 / 2:31**. UF DSI E248 CPU verification `53766844` completed in **0:02**, and E255 independent CPU grade `53766952` completed in **0:05**. They exited `0:0`.

[Fidelity and seven timing sweeps](timing-aggregate.json) · [Accuracy, NLL and tie effects](quality-aggregate.json) · [Frozen serving protocol](source/PROSPECTIVE_E248.md) · [Frozen grading protocol](source/PROSPECTIVE_E255.md) · [Checksums](SHA256SUMS)

# Decompose GAP one-view accuracy into policy expectation and assignment

The same three fixed readers and **384** title groups already have two exact supervised presentation outcomes. For a fair independent orientation, both-correct cases contribute one success, one-correct cases contribute one half, and neither-correct cases contribute zero. The exact paired assignment law therefore separates the gap expected from using one view from the realized effect of choosing one specific view for each request. A 192/192 balance uses a hypergeometric count for each orientation-specific group. Both the original balanced assignment and the later opaque hash are replayed without choosing any new salt.

| Fixed checkpoint | Exact mirrored successes | Fair one-view expected successes | Fair expected accuracy minus pooled accuracy | Original balance realized | Timed hash realized |
| --- | ---: | ---: | ---: | ---: | ---: |
| Untouched Llama | 314 | 305.5 | −2.21 pp | 312 | 299 |
| KAM | 314 | 298 | −4.17 pp | 305 | 294 |
| Dot | 315 | 302 | −3.39 pp | 309 | 301 |

With equal weight across the three checkpoint scores, fixed offset correction gives a **−3.26-point** fair one-view deficit relative to pooling. The original assignment finishes **1.78 points above** fair expectation and the later hash finishes **1.00 point below** it. Conditioning on the later assignment's **201 mirrored views** changes the fair expectation by only **−0.14 points** on average. Some assignment variability survives exact global orientation balance. These are conditional randomization calculations on the existing results. They complement the title-bootstrap accuracy interval and have a different inferential target.

UF DSI CPU job `53768199` completed in **3 seconds**, exit `0:0`. It exactly authenticated the earlier E209 and E255 grades and reconstructed the E248 serving schedule. The independent verifier then rederived all six corrected and raw single-reader assignment laws from the published marginal counts. Raw cases, scores and directions stay on HPG.

```sh
python3.11 -B fixture_e260.py | diff - generated-fixture.json
python3.11 -B verify_safe_e260.py \
  --e209 ../gap_fresh_order_calibration/receipts/held-decision.json \
  --e255 ../gap_fixed_cardinality_quality/quality-aggregate.json \
  --e248-lock ../gap_fixed_cardinality_quality/source/SCORE_LOCK_E248.json \
  --e260 aggregate.json | diff - independent-verification.json
```

[Exact assignment results](aggregate.json) · [Frozen protocol](PROSPECTIVE_E260.md) · [HPG handoff](STAGE_HANDOFF_E260.md) · [Checksums](SHA256SUMS)

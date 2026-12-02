# Native Llama key and value interchange calibration

The HPG study holds the recipient's query, mask and position IDs fixed at each intervention site in untouched Llama 3 8B Instruct. It replaces key and value projections jointly at the same six source-token positions while preserving the real attention operator. The authentic donor is the corresponding projection from the opposite clean or corrupted context. The comparison applies the authentic update at cyclically permuted positions as a dose-matched sham. The clean/corrupted baseline replay matches the original benchmark score encodings bitwise before any native edit.

The initial assessment uses 64 calibration passages. Mean word negative log-likelihood is **1.580 nats** with clean content and **3.293** with corrupted content. Each row gives the raw restoration improvement (corrupted host minus authentic), raw disruption harm (authentic minus clean host), and the same signed measures relative to their shams.

| Layer group | Authentic restoration vs host | Authentic disruption vs host | Restoration vs sham | Disruption vs sham |
| --- | ---: | ---: | ---: | ---: |
| 0–7 | +1.364 | +1.189 | +10.625 | −8.599 |
| 8–15 | +1.009 | +0.325 | +6.573 | −5.905 |
| 16–23 | +0.525 | +0.205 | +5.617 | −5.022 |

For all three groups, the shams increase loss beyond the unedited hosts in both directions. All **6,144** measured displacement blocks pass the 2% dose tolerance. The maximum observed relative change in dose after casting is **0.035%**. Matching displacement norm leaves the activation direction, token association and nuisance damage free to vary. No group passes the preregistered reciprocal sham-relative gate. The 192 held passages were never graded or used for this intervention, and no claim follows about a separate key or value mechanism or a KAM advantage. A new study should admit a native donor control on independently checked activation geometry before selecting a layer or estimating an effect.

The source preparation, generated preflight, calibration execution and owner grade used HPG jobs **53905289**, **53905290**, **53907802** and **53908397**, respectively. The GPU runs each used one Joel RTX PRO 6000. [Exact aggregate and intervals](receipts/calibration-decision.safe.json) · [Baseline parity](receipts/baseline.safe.json) · [Generated admission](receipts/timing.safe.json) · [Frozen protocol and replay](E500_SOURCE_SAFE.tar.gz)

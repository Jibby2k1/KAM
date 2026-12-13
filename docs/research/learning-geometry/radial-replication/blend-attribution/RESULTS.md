# A better blend does not establish learned specialization

We replayed ordinary and context-dependent training on two previously examined panels. For each observed token, take the neural log probability after changing the training rule minus its ordinary value. Call this Δ. The neural component originally supplied a fraction r of the blend’s probability for that token. After the change, its fraction is s. The blend’s log loss saving is exactly

    r Δ + KL(Bernoulli(r) ‖ Bernoulli(s)).

The first term values each change at its original share. The second is how much the curved log mixture gains relative to that linear estimate. This term is always positive for a nonzero change at finite log odds. Both terms use the observed token. Neither is a signal available before predicting it.

![Decomposition of the observed prediction gain](decomposition.png)

| Panel | Scorer | Initial shares | KL term | Blend saving |
|---|---|---:|---:|---:|
| RFC | Dot | −2.68 | 13.79 | 11.11 |
| RFC | Radial | −2.83 | 14.12 | 11.29 |
| CORDIS | Dot | −6.15 | 12.46 | 6.31 |
| CORDIS | Radial | −6.96 | 12.92 | 5.97 |

Numbers are millinats per target. The initial-share term was negative in all four estimates. The RFC dot interval included zero. The KL term exceeded the initial-share term in all four adjusted comparisons. This is a decomposition of observed gains. It cannot establish that changing the KL term in isolation will improve predictions.

## Did gains track existing strengths?

Yes, in a limited sense. Neural log probability changes covaried positively with initial neural share in all four cases. But the standalone loss worsened enough that the share-weighted changes averaged below zero. The primary criterion required a positive initial-share contribution.

Cycling count scores in both directions within documents while matching the token and half-nat bins of ordinary surprise left only 14.8–15.0% of RFC and 8.97–9.05% of CORDIS positions eligible to move. For the initial-share term alone, averaged over all positions, factual pairing exceeded the matched alternative by 0.14–0.15 millinats on RFC with intervals including zero, and 0.16–0.18 on CORDIS with intervals above zero. The stronger claim that learning consistently targeted weak-count contexts failed its planned checks. A small or sparse effect remains possible.

## Scope

This exploratory replay used 1,024 documents per panel, 150 targets each, six starts and four orders. The 50,000 paired bootstrap draws resampled starts, orders and RFC documents or 166 CORDIS calls with adjustment for 88 comparisons. Replaying 96 fits took 7,652 L4 seconds across 24 jobs. No additional held panel entered this test.

[All estimates](tests.csv) · [Decision rules applied](decision.log) · [Independent verification](independent.log)

[Per-token identity and proof](../blend-gain/README.md)

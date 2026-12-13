# Can a single weight replace training for the blend?

A count model predicts from past frequencies. A network predicts from learned features. We changed the network’s training objective so that half its loss comes from predicting on its own and half from predicting alongside counts. Can an ordinary network catch up just by changing how heavily we weight the two predictions?

**The training change helped the blend across both scoring rules.** Its advantage survived giving the ordinary model a separately selected weight. The standalone network assigned less probability to the observed tokens on geometric average. These results support learning to contribute to a mixture. They leave the architectural comparison open.

## Registered comparison

Both arms choose the neural weight on development data. Positive numbers are millinats per target saved by anchored training. Perplexity uses the same tokenization and targets within each row.

| Source | Scorer | Loss saved and adjusted interval | Fixed 50/50 perplexity, ordinary → anchored |
|---|---|---:|---:|
| RFC | dot | 9.52 [6.28, 11.99] | 123.89 → 122.52 |
| RFC | radial | 9.60 [6.76, 12.63] | 123.56 → 122.17 |
| CORDIS | dot | 5.80 [4.43, 7.06] | 93.95 → 93.36 |
| CORDIS | radial | 5.52 [3.96, 7.00] | 93.82 → 93.26 |

Each source has 1,024 works with 150 targets each. Six training starts cross four orders per scorer. The anchored blends passed loss and log-rank gates against ordinary training and the control that shifts the training weights to other windows. We resampled starts, orders and RFC documents or 166 CORDIS funding calls jointly for 50,000 draws, adjusting for 72 contrasts. Organizations recur across calls. Both sources have been studied before. RFC results informed the hypothesis.

[Protocol](PLAN.md) · [Decision rules](STATS.md) · [RFC scores](rfc_scores.csv) · [CORDIS scores](cordis_scores.csv) · [RFC intervals](rfc_tests.csv) · [CORDIS intervals](cordis_tests.csv)

## A stronger opponent with hindsight

Freeze component calibration. Let the ordinary model choose the best single weight on each entire test panel. The fixed equal anchored blend beat the numerical lower bound on ordinary loss in 96 of 96 matched fit-panel comparisons. The narrowest margin was 3.55 millinats. The development-selected anchored blend cleared that bound in 62 of 96. These comparisons reuse fits and documents. They do not exclude a context-dependent gate.

The [Lean proof](proof/README.md) establishes the bound in real arithmetic. Independent checks reproduced all 144 interval endpoints and checked the recorded derivative signs and bracket consistency. Token probabilities were discarded, so those derivatives cannot be independently reconstructed from the summaries. Five accuracy ties had floating-point sign residuals. Integer counts gave the same decisions. [Brackets](certificates.csv) · [Audit](audit.log)

## Why can the network get worse while the pair improves?

![Contribution of the network and averaging to the fixed blend](tradeoff.png)

For observed-token probabilities p and c, define J as the logarithm of the arithmetic mean divided by the geometric mean. Then

    J = log((p+c)/(2√(pc)))
    blend loss = (network loss + count loss)/2 − J
    blend saving = network saving/2 + change in J

On CORDIS with dot scoring, the network lost 32.00 millinats alone. That costs the blend 16.00. The averaging benefit grew by 22.31, leaving 6.31 saved. This identity describes the observed probabilities. More disagreement by itself need not improve prediction.

This decomposition and the direct comparison of training effects are exploratory. The extra blend saving for radial over dot was +0.18 [−2.04, +2.57] on RFC and −0.34 [−1.60, +0.88] on CORDIS, with adjustment over 20 contrasts. Both intervals include zero. A direct comparison of the two trained blends was also inconclusive. [Effects](effects.csv) · [Loss identity](../journal-mixture/proof/JointMix.lean)

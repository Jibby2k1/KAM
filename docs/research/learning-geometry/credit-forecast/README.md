# Could we predict how training would affect new text?

**The direction held in all five available comparisons.** Giving surprising tokens more weight helped on the new research abstracts and hurt on fresh Reuters stories. The ordinary additive head showed the same pattern as the spline. The original six-comparison test remains incomplete because too few unused federal bills survived screening.

![Forecasts and simultaneous intervals for the effect of surprise weighting](forecast.png)

Blue shows measurements. Green uses the new collection's mix of predictable and surprising transitions. Orange repeats the earlier average. Positive values favor surprise weighting over ordinary training of the same head.

## What did we predict?

Our [earlier breakdown](../credit-composition/) split next-token predictions into five groups by how surprising the actual token was after the previous one. A smoothed count table from the original training corpus defined the groups, with boundaries at 2, 4, 6 and 8 nats. For each group we already knew the average change in loss when we gave surprising tokens more weight during adaptation.

We froze those changes and the models. For an outside collection, we averaged each group's earlier effects equally across rOpenSci and The Carpentries. For Reuters we used only earlier Reuters results. We then multiplied these five coefficients by the proportions of the new text falling in each group and added them up. The simpler forecast repeats the corresponding old average without using the new proportions.

This predicts **an aggregate change in loss given a sample of text**. We used the actual tokens to calculate frequencies before model scoring. This is not an online way to tell whether the next token will be surprising. Both forecasts predicted the same signs. Their differences concern magnitude.

| Spline comparison | Old average | Frequency forecast | Measured saving with adjusted interval |
|---|---:|---:|---:|
| Reuters → Reuters | −8.24 | −4.00 | −5.44 [−7.67, −3.31] |
| Reuters → ICML | +8.34 | +3.47 | +5.87 [4.82, 6.89] |
| Reuters → The R Journal | +8.34 | +5.31 | +5.16 [3.69, 6.50] |
| BillSum → ICML | +11.47 | +6.40 | +6.95 [6.23, 7.67] |
| BillSum → The R Journal | +11.47 | +8.23 | +9.57 [8.12, 11.17] |
| BillSum → BillSum | — | — | Insufficient eligible documents |

All figures are millinats per target. On the available five comparisons mean absolute forecast error fell from **2.97 to 1.18** for the spline and **3.59 to 1.08** for additive. These averages are descriptive. The planned error comparison required all six cells. The coefficients did not perfectly calibrate the effects. For example, both Reuters-to-ICML point forecasts missed the spline interval.

## What actually made better predictions?

Perplexity on the same 149 targets per window, lower is better. Each short predictor is mixed equally with the same frozen long decoder. The table baseline uses full two-token backoff counts and also mixes with the decoder.

| Training → evaluation | Decoder | Ordinary spline blend | Weighted spline blend | Weighted additive blend | Count blend |
|---|---:|---:|---:|---:|---:|
| Reuters → Reuters | 53.83 | 51.41 | 51.69 | 51.62 | **33.48** |
| Reuters → ICML | 154.36 | 162.91 | 161.96 | 159.31 | **80.68** |
| Reuters → The R Journal | 243.05 | 246.64 | 245.37 | 239.03 | **139.75** |
| BillSum → ICML | 145.18 | 152.61 | 151.55 | 149.88 | **79.37** |
| BillSum → The R Journal | 240.54 | 236.31 | 234.06 | 230.39 | **140.28** |

The weighted spline's top-one accuracy exceeded the weighted additive head's on each panel, yet its perplexity was worse in each. Even with the improvement over ordinary adaptation, the weighted spline trailed the untouched decoder on three of the four outside comparisons in perplexity. The count blend led on both metrics throughout. This is evidence about learning and test composition, with no demonstrated spline-specific advantage in log loss or stronger backbone pretraining.

## Validation and scope

- Three disjoint evaluation panels, 128 windows each. Each panel contributes 19,072 targets per predictor and start. The same outside documents are reused for both training sources. Three paired starts and two decoder branches per start. Mean log losses before exponentiation.
- Screened source IDs, titles, bylines where known, duplicates, shared token spans and lexical overlap against the identified archive. Reconstructed all 384 windows from original files and verified 46,080 distinct contiguous 32-token spans. No structured Reuters bylines. Unknown aliases, common events or earlier preprints may remain.
- Sampled 50,000 paired bootstrap draws over starts and evaluation groups, sharing draws across arms. Reuters has 127 groups, ICML 125 and The R Journal 120. Two-sided tails of 0.025/14 retain the original correction for two heads, six sign comparisons and one forecast-error test each. All available sign intervals exclude zero and all three starts agree per comparison. Only two outside publishers and fixed training samples.
- The original federal BillSum panel required 128 documents. After earlier use, title, duplication and span exclusions, at most 40 remained. A second, more permissive screen bounded the total at 43. No reuse or replacement. No full confirmation claim.
- Local records show [forecasts](forecasts.csv) frozen on December 15, 2026 at 15:31:42 UTC, before scoring began at 15:31:47 UTC. This is a private preregistration with local timestamps, not a public time attestation. Forecast file SHA256 is `b4ada943578292f20012f87d20160d2e5fb103fa6a878d7d600fe8932a739ec4`. Independent log-space replay checked ten evenly spaced windows in each of 15 start and panel runs across all eight predictors. A separate count calculation reproduced the forecasts. No weights were updated on these evaluation panels.

[All scores including top-one accuracy](scores.csv) · [Intervals and individual starts](tests.csv) · [Chart code](figure.py). Wire means Reuters, bill means BillSum. D and S indicate additive and spline heads. O, C and X denote ordinary, surprise-weighted and randomly reassigned weights respectively. Top-one scores are fractions.

### Collections

[Reuters-21578, Distribution 1.0](https://kdd.ics.uci.edu/databases/reuters21578/reuters21578.html), ApteMod via [NLTK](https://github.com/nltk/nltk_data/blob/gh-pages/packages/corpora/reuters.zip), Reuters Ltd. and Carnegie Group, academic research. [BillSum](https://huggingface.co/datasets/FiscalNote/billsum/tree/3d8510441c06a3d9dfb32eb0d7f80151730bcc4f), Kornilova and Eidelman. [ICML 2024, PMLR volume 235](https://proceedings.mlr.press/v235/) at [pinned revision](https://github.com/mlresearch/v235/tree/d8ed297cedc9746e50104a7f191c9b6ab039bd70). [The R Journal](https://journal.r-project.org/) at [pinned revision](https://github.com/rjournal/rjournal.github.io/tree/6a4bde64605f491d21ecec8dd89021f8ea6ecc41). Outside evaluations use English abstract prefixes. The ICML scores measure predicting text from conference papers, not solving the research problems they discuss. Only aggregates are released.

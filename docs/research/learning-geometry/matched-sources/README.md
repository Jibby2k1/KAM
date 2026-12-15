# Which predictions get the weight?

The [original sign change](../branch-transfer/) was real. Turning two learned query corrections back on helped the nonlinear decoder on text from familiar sources and hurt it elsewhere. But do those samples ask the decoder to predict comparable things?

![How five choices of weights change the measured benefit](mix.png)

Each dot measures loss with both corrections off minus loss with them on, averaged across 16 starts at 512 updates. A positive number means the correction helped. The model stays fixed as you move down the chart.

## The registered comparison

Pool Reuters and BillSum (153,600 predictions) and compare separately to Europe PMC (38,400) and Kubernetes (15,000). Match the exact target token first. Then also match position third, previous-token training frequency (0–9, 10–99, 100–999, ≥1,000) and training bigram count (0, 1–3, 4–31, ≥32). In each cell, both sources receive the smaller count. This retrospective test uses the true answer and cannot route predictions at inference.

| External source | Original familiar / external | Matched familiar / external | Matched difference, adjusted 95% | Matched mass |
|---|---:|---:|---:|---:|
| Europe PMC | +4.885 / −2.115 | −6.126 / −4.554 | −1.573 [−4.809, +1.691] | 23,965 |
| Kubernetes | +4.885 / −4.328 | −6.591 / −5.657 | −0.934 [−4.250, +2.416] | 9,453 |

All entries except mass are millinats saved per token. Both matched sides lost in all 16 starts for both comparisons. The familiar advantage fell by 8.573 [5.677, 11.443] and 10.148 [7.133, 13.121]. The remaining gaps are uncertain. The matched linear control also lost on both sides, with reliably larger losses on familiar text.

The matched mass represents 62% and 63% of external totals but only 15.6% and 6.2% of familiar totals. This is a sum of weights. Even with corrections disabled, loss on the two sides differed (4.77 vs 4.93 and 4.93 vs 5.14 nats). Matching leaves some differences in difficulty.

## Why the conclusion depends on the question

The sample sizes differ. As a descriptive check, using the smaller **proportion** per cell leaves both sides negative but reverses the sign of the remaining gap. Using familiar proportions on those same shared cells brings back the original pattern, +2.145 vs −14.619 and +1.881 vs −16.254. Simply excluding unsupported cells cannot explain the change. How much each shared cell counts matters too.

In the target-only comparison, tokens seen 100–999 times in training, excluding standalone space, account for 5.40 and 5.38 millinats of the familiar decline of 10.66 and 12.00. These contributions include the change in weight. They do not measure performance inside a frequency band.

## Checks and limits

These are opened panels. We reproduced the original fit digests and intervention arrays before analyzing individual predictions. The 32 registered comparisons use 50,000 bootstrap draws over paired starts and source units (windows within each familiar source, journals or Kubernetes groups), with observed weights fixed, Bonferroni adjustment and at least 13 agreeing starts for direction. Neither architecture retained the required positive familiar and negative external effects on both fine matches. Alternative weights and frequency accounting are exploratory. No source causation or equality follows.

[Worked example and four Lean results](DERIVATION.md) · [Estimates](metrics.csv) · [Intervals](gates.csv) · [Alternative weights](sensitivity.csv) · [Frequency contributions](frequency.csv) · [Plot](plot.py). CSV losses use nats. O denotes the paired nonlinear correction and L its linear control.

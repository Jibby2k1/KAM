# Calibrate the strength of the four selected support weights

On a fixed adapter input, changing positive inverse temperature preserves the ranking of candidate supports. Inside the selected set it changes their mixture. The derivative of the weighted read in any scalar direction is the softmax covariance of the route score and the value in that direction. A larger weight on the highest scoring item can therefore help or hurt along different output directions. Earlier layers may change later query states, so this local identity gives no monotonicity guarantee for end-to-end perplexity. [Covariance calculation in Lean](TemperatureCalibration.lean) · [Support-bank interventions](FIXED_MEMORY_SUPPORT_ABLATION.md)

Use the trained fixed-memory KAM checkpoints at all three fit seeds. At each adapter layer apply the same inverse temperature from **0.5, 0.75, 1, 1.25, 1.5, 2**, leaving the four-address budget and all parameters fixed. On 32 official PG-19 validation books, use one publisher-locked window per selected book and score the last 1,024 targets from a 4,096-token input. These books are disjoint from the PG-19 training and test book lists. Choose one common inverse temperature by minimum mean validation NLL across seeds, with exact ties favoring the nearest value to 1. Keep all GovReport and WikiText scores out of selection.

After locking the scalar, compare it with the native value 1 on the 26 WikiText and 26 GovReport windows from the support-bank intervention. Target indices, projection chunks and comparison seeds remain fixed. Run the held-out scoring only after the disjoint selection job locks the result. Report each corpus's paired perplexity difference, with confidence intervals over documents. Require at least **1% lower** perplexity, a paired upper bound below zero and a favorable change in at least two seeds on both corpora. This is a transfer check for the calibration scalar on two previously evaluated document pools.

## Disjoint held-out transfer

Development PG-19 selected inverse temperature **1.25** across the three seeds. Mean NLL moved from **2.3066710 to 2.3066642**, a development improvement of about seven millionths of a nat per token.

| Held-out 4K windows | Native inverse temperature 1 | Locked inverse temperature 1.25 | Paired perplexity change [95%] |
|---|---:|---:|---:|
| GovReport (26) | 5.8171 | 5.8149 | −0.038% [−0.062%, −0.015%] |
| WikiText (26) | 6.8542 | 6.8534 | −0.013% [−0.037%, +0.016%] |

The direction was favorable for all three seeds in both sets. The gain was far below the 1% threshold, and WikiText's interval included zero. The native weighting remains the reference. [Signed summary](../../results/general_benchmarks_evidence_loss/fixed-support-temperature-summary.json) · [HPG accounting](../../results/general_benchmarks_evidence_loss/fixed-support-temperature-scheduling.txt)

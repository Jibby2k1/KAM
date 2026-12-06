# Classic capability checks of the 12.58M-target decoders

The held FineWeb-Edu and technical-manual likelihood gains did not carry to a consistent gain on these task metrics. Both widths used identical subsets and final training exposure. Each task retained 512 items across six arms and three paired seeds. These are fixed subsets for small from-scratch decoders.

| Task and scoring rule | Width | Correct labels | Dot | Shifted labels | Wider lexical | Short dense | Wide dense |
|---|---:|---:|---:|---:|---:|---:|---:|
| LAMBADA exact | 192 | 5.14% | 6.71% | 6.84% | 5.79% | 0.00% | 0.00% |
| LAMBADA exact | 288 | 9.90% | 7.10% | 8.46% | 7.29% | 0.00% | 0.00% |
| HellaSwag summed | 192 | 25.78% | 25.59% | 25.07% | 25.59% | 26.50% | 27.15% |
| HellaSwag summed | 288 | 25.59% | 26.30% | 26.17% | 25.91% | 26.56% | 26.17% |
| HellaSwag per character | 192 | 25.72% | 25.00% | 24.54% | 24.48% | 25.26% | 24.22% |
| HellaSwag per character | 288 | 24.41% | 24.87% | 24.15% | 26.11% | 23.70% | 24.41% |
| ARC-Easy summed | 192 | 29.88% | 29.95% | 29.75% | 29.36% | 29.43% | 28.45% |
| ARC-Easy summed | 288 | 29.30% | 29.23% | 31.12% | 30.53% | 27.99% | 28.26% |
| ARC-Easy per character | 192 | 27.60% | 27.47% | 26.56% | 27.21% | 26.24% | 25.39% |
| ARC-Easy per character | 288 | 26.82% | 26.43% | 26.69% | 27.73% | 26.37% | 25.20% |

For LAMBADA final-word exact match, the correct-label advantage over dot is **−1.56 [−3.58, 0.39] percentage points** at width 192 and **+2.80 [0.33, 5.66]** at width 288. At width 288 the comparison with age-shifted labels remains unresolved at **+1.43 [−0.72, 3.71]**. The wider LAMBADA contrast is an individual paired result across several endpoints. The study did not adjust intervals for multiple comparisons or test a width interaction. All HellaSwag and ARC-Easy paired comparisons with dot include zero under both choice rules. Uniform-choice reference accuracy is 25.00% for HellaSwag and 25.03% for ARC-Easy. Final-word generation has no analogous uniform-choice reference.

The fixed-overlap audit excluded zero items under the 32-token rule. The audit had no string of length 32 to screen for 11 HellaSwag and 305 ARC-Easy items. This exact check does not exclude overlap at shorter spans. The audit also checked that padding and future edits do not affect the scored prefix with the specified causal masking. Aggregate scores include target PPL, every control and paired intervals. The paired intervals resample both items and seeds. HPG 54424515 completed all 36 tasks. This experiment leaves general benchmark gains unresolved and cannot support comparisons with leaderboard results on full datasets.

- [Frozen protocol](PROTOCOL.md)
- [Aggregate scores and intervals](summary.json)

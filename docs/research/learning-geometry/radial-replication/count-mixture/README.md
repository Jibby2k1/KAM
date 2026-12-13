# The larger improvement came from combining predictions

On 1,024 RFC abstracts, all four equal-weight mixtures beat both ingredients on log loss, log rank and first-choice accuracy. Signed dot perplexity fell from 155.42 to 123.74 and accuracy rose from 13.35% to 15.04%. Counts alone scored 162.44 and 14.64%. Adding counts reduced the signed-training advantage for both scorers. The remaining difference was uncertain. These 153,600 targets were previously examined.

## Matched results

We used the width-192 three-position models after four passes over the same 32,768 training windows. The count table saw each training window once. Each neural fit used its original development temperature. The mixture averages probabilities after calibration and requires extra storage and inference. “Signed” denotes training only. The neural models all clamp current-token weights at evaluation.

| Predictor | Loss in nats | Perplexity ↓ | Top-one ↑ | Mean reciprocal rank ↑ |
|---|---:|---:|---:|---:|
| Count alone | 5.09031 | 162.44 | 14.64% | .23502 |
| Dot signed | 5.04615 | 155.42 | 13.35% | .21960 |
| Dot clamped | 5.05334 | 156.54 | 13.40% | .21983 |
| Dot signed + count | 4.81821 | 123.74 | 15.04% | .24126 |
| Dot clamped + count | 4.81938 | 123.89 | 15.08% | .24155 |
| Radial signed | 5.04875 | 155.83 | 13.37% | .21971 |
| Radial clamped | 5.05334 | 156.54 | 13.42% | .21998 |
| Radial signed + count | 4.81683 | 123.57 | 15.06% | .24150 |
| Radial clamped + count | 4.81673 | 123.56 | 15.09% | .24178 |

![Paired effects](mix.png)

## What did signed training add?

Positive values mean lower loss from signed training. The last column measures the change in that advantage, with common paired draws. Units are millinats per target.

| Scorer | Without counts | With counts | Change |
|---|---:|---:|---:|
| Dot | 7.192 [3.221, 11.822] | 1.168 [−1.361, 4.056] | −6.024 [−8.134, −4.047] |
| Radial | 4.591 [1.113, 7.947] | −0.098 [−1.836, 1.736] | −4.689 [−6.412, −2.815] |

The 50,000 paired draws resample six starts, four data orders and 1,024 documents. The 95% intervals adjust for 42 comparisons. Both interactions passed the joint loss and rank test for attenuation. Neither mixture established a remaining signed advantage. These results do not show equivalence or establish radial superiority. There was no preregistered head-to-head test of the two scorers.

The [proof](proof/README.md) explains why some attenuation is expected. Averaging with the same count prediction contracts each nonzero log-loss difference for positive target probabilities. The amount varies across tokens. A smaller average effect alone cannot tell us whether the neural model learned the same features as the count predictor. [Explore a constructed reversal](https://www.raulv.dev/KAM/count-reversal.html).

[Design](PLAN.md) · [Scores](scores.csv) · [All adjusted tests](tests.csv) · [Decisions](decision.log) · [Independent audit](audit_mix.log)

All 24 single-GPU jobs completed in 7,463 combined L4 seconds. The audit recovered the archived neural trajectories and count baseline. Run `python decision.py` and `MPLBACKEND=Agg python show_mix.py` from the released tables. Raw reconstruction and resampling require private document arrays.

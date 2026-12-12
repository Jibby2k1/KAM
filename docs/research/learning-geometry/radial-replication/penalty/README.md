# Do the layers need the same attention rule?

[Which training source changed the effect?](../crossed/README.md)

**The first-layer edit helped whitespace continuation on a fresh NumPy panel. Its overall gain over untouched radial attention failed the replication rule.** Removing only the second-layer cost increased mean loss on both collections. These are interventions on frozen networks. Training a hybrid from scratch is a different question.

![Paired starts and training samples on the two source panels](compare.png)

## Replication on NumPy

We froze the first-layer test after the standard-library study below. The same 72 fits scored 48 previously unused NumPy module openings in 18 path groups, with 7,200 targets including 909 continuations. The models have 1.71M parameters and saw 4.915M next-token targets apiece drawn equally from news and PubMed. Two disjoint training samples used the same nine initializations and two orders. Only evaluation text changed between panels.

| Evaluation rule | NumPy perplexity | Standard library perplexity |
|---|---:|---:|
| Trained dot | 1263.60 | 1108.14 |
| Trained radial | 1225.88 | 1095.54 |
| Remove first cost | 1214.49 | 1082.69 |
| Remove second cost | 1316.98 | 1171.43 |
| Remove both | 1316.87 | 1166.01 |

| NumPy gain from removing first cost | Mean | Samples A / B | Positive starts | Lower limits by group / start | Pass |
|---|---:|---:|---:|---:|---|
| Overall vs radial | 9.34 | −3.77 / 22.45 | 7/9 | −3.05 / −14.42 | No |
| Overall vs dot | 39.64 | 45.47 / 33.82 | 8/9 | 33.26 / 12.29 | Yes |
| Continuation vs radial | 34.13 | 22.40 / 45.86 | 8/9 | 24.53 / 19.80 | Yes |

Positive is better in millinats per total target. All three had to pass the [replication rule](replication-PLAN.md). The model saved 33.57 predicting the binary whitespace event and 0.56 choosing the exact character on continuations. The other transitions together cost 24.79. The net improvement depended on which training sample produced the weights. The same dependence appeared on the standard library. Because the fits are shared, the second panel tests transfer to new text only.

Both panels use the first 151 tokens of each eligible file with at least eight consecutive-whitespace transitions. We screened 32-token overlaps against training, earlier panels and accepted modules, including across these two collections. These short, selected prefixes can contain docstrings and comments. Perplexities are high under this source shift. Neither panel measures programming ability. All 432 checkpoint hashes per replay matched. NumPy used 18 L4 tasks and 828 GPU seconds.

## Reproduction

Run `python analyze.py` and `python replicate.py` with NumPy to reproduce both decision tables. The [first](aggregate.npz) and [second](numpy-panel.npz) archives contain loss contributions by sample, seed, order, model, transition and component, plus anonymous grouped sums, sizes and geometric diagnostics. Run `python chart.py` and `python compare.py` with Matplotlib for the figures. The [training code](scale.py), [fixture](check.py) and intake and extraction scripts document the original run layout. Replaying training requires the original tensors and CUDA. No source text or fitted weights are included. See [training controls](../online/README.md) and [BillSum motivation](../layout/README.md).

## More attention to spaces can make prediction worse

On 234 previously unused Python standard-library prefixes, removing the explicit key cost increased average log odds of attending to whitespace in all six heads. **The primary test failed.** Predicting more whitespace helped during runs but hurt overall. These are byte-stream next-token scores on 35,100 targets. They do not measure code generation.

![Attention changes and prediction effects](penalty.png)

| Frozen comparison | PPL | Continuation loss contribution | Overall NLL |
|---|---:|---:|---:|
| Dot trained | 1108.14 | 505.83 | 7010.43 |
| Radial trained | 1095.54 | 520.63 | 6999.01 |
| Remove both costs | 1166.01 | 509.02 | 7061.35 |
| Shuffle costs | 1157.60 | 522.96 | 7054.10 |
| Remove first only | 1082.69 | 484.88 | 6987.20 |
| Remove second only | 1171.43 | 546.75 | 7065.98 |

Loss units are millinats per overall target. There were 4,412 continuations. Of the 11.61 saved there by removing both costs, 10.55 came from predicting the whitespace class and 1.06 from choosing the character within that class. That intervention cost 73.89 on transitions between non-whitespace tokens. Entering runs saved 18.21 and exiting cost 18.27.

| Continuation contrast | Mean | Training samples A / B | Starts positive | Lower bounds by package / start |
|---|---:|---:|---:|---:|
| Radial minus trained dot | 14.80 | 5.74 / 23.86 | 7/9 | 9.03 / 0.72 |
| Radial minus removal | 11.61 | −3.24 / 26.47 | 6/9 | 3.71 / −0.36 |
| Shuffle minus removal | 13.94 | 2.14 / 25.74 | 8/9 | 7.65 / 5.92 |

Only the last cleared all thresholds in the [protocol](PLAN.md). We used 89 top-level package or standalone-file clusters and paired starts. The first-layer-only gain over radial was −6.88 in A and +30.49 in B. This secondary finding is exploratory. Removing a cost at evaluation leaves the original training history intact.

For key j, radial attention subtracts cⱼ = ‖kⱼ‖²/(2√d) from the scaled dot score. At a fixed query, removing that cost multiplies each unnormalized weight by exp(cⱼ). The change in whitespace log odds is the log ratio of the mean multipliers within whitespace and other keys, weighted by their original attention. We reconstructed the two group log partitions within 9.54e−7 on 32,078 eligible queries per head and fit, excluding 3,022 without both classes. The mean shifts were +0.61, +0.75, +0.50 in layer one and +0.22, +0.69, +0.47 in layer two. In the full removal intervention the second layer receives changed inputs. Its frozen odds alone cannot predict the downstream effect.

All 432 hashes and 72 training trajectories replayed exactly. Adding a common score offset changed loss contributions by at most 2.01e−7 nats. The adjacent control reassigned 2,236,466 of 2,650,050 visible key positions per head, including 1,892,510 with distinct token IDs. Identical costs can make a reassignment inert. HPG used 18 L4 tasks and 841 GPU seconds.

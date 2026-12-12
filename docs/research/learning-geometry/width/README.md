# Width accounts for the earlier WikiText gain

**Sharing the input and output byte code showed no reliable benefit at matched width.** Moving from 10 to 18 dimensions improved WikiText prediction in every seed for both queries, with or without sharing, at both training budgets. Dot had lower mean loss than the nonlinear KAM query throughout the endpoint comparisons. The size of that gap depended on how the wider models started.

The earlier equal-budget comparison gave the shared model 18 dimensions and the separate model 10. It answered which allocation worked better. This follow-up fills in the two missing combinations. It reuses 16 verified fits, adds 16 matched fits and checks 16 more fits initialized with all 18 directions active. The byte sequences, update budgets, initial decoder weights and four paired seeds match. At the same width, sharing removes one byte-code table, saving 2,560 or 4,608 trainable weights. Both projections stay independent.

![Paired decomposition of the earlier advantage into sharing and width](decomposition.png)

## What each change bought

At 4,096 updates, widening the shared model saved 0.10104 bits per byte for dot and 0.10881 for KAM. Widening the separate model saved 0.07262 for dot and 0.09857 for KAM. Averaging the two paths between the original designs gives the following exact decomposition up to rounding. Positive means lower loss.

| WikiText savings | Dot, bits/byte [95% interval] | KAM, bits/byte [95% interval] |
|---|---:|---:|
| Widening at fixed sharing | +0.08683 [0.07681, 0.09638] | +0.10369 [0.07490, 0.13273] |
| Sharing at fixed width | −0.01209 [−0.02958, 0.00539] | −0.01442 [−0.03387, 0.01071] |
| Earlier shared 18 versus separate 10 | +0.07474 [0.05367, 0.09622] | +0.08927 [0.04633, 0.13722] |

These estimates include the parameters gained by widening and saved by tying. They do not assign the gain to a particular mechanism. The wider shared model still makes sense at the earlier 29,132-weight budget. There is no evidence here to tie the code for better likelihood when the width is already fixed.

## Does sharing change the KAM result?

At 4,096 updates the primary models began with ten active directions. Lower loss and lower byte perplexity are better.

| Code choice | Weights | Wiki dot bits / PPL | Wiki KAM bits / PPL | CRS dot bits / PPL | CRS KAM bits / PPL |
|---|---:|---:|---:|---:|---:|
| Shared 10 | 26,572 | 2.96079 / 7.785 | 2.98723 / 7.930 | 4.13734 / 17.598 | 4.15824 / 17.855 |
| Separate 10 | 29,132 | 2.93448 / 7.645 | 2.96769 / 7.823 | 4.16140 / 17.894 | 4.18316 / 18.166 |
| Shared 18 | 29,132 | 2.85974 / 7.259 | 2.87842 / 7.353 | 3.97524 / 15.728 | 4.05251 / 16.593 |
| Separate 18 | 33,740 | 2.86186 / 7.270 | 2.86912 / 7.306 | 4.00471 / 16.052 | 4.09091 / 17.041 |

KAM gain is dot loss minus KAM loss. The interaction is that gain with separate codes minus the gain with shared codes. A negative interaction means sharing improved KAM's standing relative to dot. Intervals resample complete seed pairs and held documents.

| Panel and width | Interaction at 2,048 [95% interval] | Interaction at 4,096 [95% interval] |
|---|---:|---:|
| WikiText 10 | −0.00507 [−0.01268, 0.00085] | −0.00677 [−0.03908, 0.02533] |
| WikiText 18 | +0.00161 [−0.02122, 0.02429] | +0.01142 [0.00178, 0.01884] |
| CRS 10 | −0.00143 [−0.05743, 0.06652] | −0.00086 [−0.08357, 0.08189] |
| CRS 18 | −0.01285 [−0.07478, 0.05669] | −0.00893 [−0.16790, 0.09918] |

The final WikiText width-18 interaction favored separation, but its lower bound fell short of +0.005, the earlier interval included zero and the seed-only t interval was [−0.00285, 0.02569]. The primary results therefore establish neither a persistent query interaction nor practical equivalence. On the CRS transfer panel, sharing saved 0.024 to 0.038 bits per byte on average at the final checkpoint across the four primary comparisons. Each width-specific interval crossed zero.

![Sharing effects and query interactions](effects.png)

## Sensitivity to how the wide model starts

With all 18 directions active from initialization, sharing made WikiText dot worse by 0.02484 bits per byte [0.01612, 0.03601] at the final step. It made KAM worse by an estimated 0.00353 [−0.00781, 0.01568]. KAM's deficit narrowed from 0.04436 to 0.02304. **The relative improvement came from a larger loss for dot.** The interaction was −0.01733 [−0.02338, −0.01108] at 2,048 and −0.02132 [−0.03060, −0.01119] at 4,096. All four seeds favored the latter relative change. This effect did not resolve on CRS.

A post hoc paired comparison between the two width-18 initializations found a shift in interaction of −0.03273 [−0.04594, −0.01964] at 4,096. At 2,048 the interval included zero. The initialization changes the projections and the starting predictor as well as the number of active directions. The shift cannot be attributed to rank alone.

![Held prediction over training](training.png)

The observed panels are previously opened diagnostics. Only four seeds were used. A pretraining advantage would need a reproducible positive KAM gain over matched dot, with a further interaction to attribute that gain to sharing. No tested setting met that standard. The conclusion concerns this query transform in a small decoder.

[Design and representation diagnostics](METHOD.md) · [All trajectories, contrasts and intervals](scores.json) · [Post hoc initialization contrast](sensitivity.json)

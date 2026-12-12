# Does the trained reader use the norm penalty?

Both pooled readers relied on the rule they trained with. Switching dot to radial at inference lost **10.91 points** on the all-assignment test. Removing the penalty from radial lost **5.02 points**. The trained radial reader also depended on which head supplied the penalty.

![Frozen interventions](effects.png)

The [confirmation](../../README.md) tested each reader with its own score rule. Here we held the trained weights and input constant. The dot score is the scaled inner product. The radial rule subtracts the scaled squared key length divided by two. In a separate control each head received the next cyclically assigned head's penalty at that same token. This retains all three penalty values per token, but changes which one is applied. This is an active intervention and can disrupt the model.

| Intervention | Dot trained, strict | Radial trained, strict | Dot trained, loss | Radial trained, loss |
|---|---:|---:|---:|---:|
| Own rule | 97.89% | 99.38% | .01925 | .00632 |
| Switch first block | 96.67% | 98.79% | .03090 | .01287 |
| Switch second block | 89.44% | 95.71% | .07997 | .05806 |
| Switch both blocks | 86.97% | 94.37% | .10989 | .07697 |
| Rotated penalties in both | 86.72% | 96.35% | .13478 | .04438 |

All 32 starts saw the same 1,024 held paired questions under all 16 assignments. Strict success requires every assignment. Binary log loss is in nats per individual answer. Switching the second block alone was more damaging on average. The two block effects need not add because the first block changes the inputs to the second.

## Decisions

Relative to switching both blocks, each original score cleared the one-point criterion and reduced loss. The one-sided lower bounds for dot and radial were +7.84 and +4.06 points and .06145 and .05567 nats saved. The comparison of correct versus rotated penalties also passed on radial-trained weights, with observed gains of 3.03 points and .03806 nats and lower bounds of 2.11 points and .02442 nats. On dot-trained weights both penalty variants hurt. Their difference was unresolved. All eight bounds used 20,000 paired crossed resamples of families and starts at the .05/8 quantile.

This identifies dependence on the learned scoring convention. It does not establish that the radial architecture trains better or that the norm penalty will improve an existing dot model. See the [KL identity and verified derivation](THEORY.md) for what the penalty necessarily changes at fixed keys.

[Plan](PLAN.md) · [All contrasts](results.log) · [Replay checks](audit.log). The 384 hashes, 64 training traces and original logits matched. This is an exploratory intervention on the opened synthetic panel. Sixteen L4 tasks used 712 GPU seconds.

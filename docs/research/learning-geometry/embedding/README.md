# Whitening did not establish an advantage for the nonlinear query

**Stop after the planned longer run.** With whitened coordinates, the nonlinear KAM query used more bits than dot on WikiText in every seed at both endpoints. Whether whitening itself changes the query gap remains inconclusive. The intervals include both zero and the prespecified useful gain of 0.005 bits per byte.

![Query gain and interaction by source and training budget](gains.png)

## What changed when training doubled?

Gain means dot loss minus nonlinear loss. Interaction is the change in that gain under whitening. Positive interaction can mean a smaller loss even when the nonlinear model still trails dot. All numbers below are bits per byte with paired 95% bootstrap intervals for the interaction.

| Panel | Steps | Ordinary gain | Whitened gain | Interaction |
|---|---:|---:|---:|---:|
| WikiText | 2,048 | −0.03896 | −0.03675 | +0.00221 [−0.00602, +0.01034] |
| WikiText | 4,096 | −0.03525 | −0.03906 | −0.00381 [−0.01504, +0.00747] |
| CRS | 2,048 | −0.01712 | −0.03203 | −0.01491 [−0.04108, +0.01262] |
| CRS | 4,096 | −0.01951 | −0.06115 | −0.04164 [−0.09527, +0.01072] |

At 4,096 updates the whitened WikiText query gain was −0.03906 [−0.05133, −0.02820]. A paired seed-only t interval also excludes zero [−0.06024, −0.01787]. On CRS the whitened gain interval excludes zero under crossed resampling but spans zero under the seed-only check. Transfer is uncertain.

## Final held prediction

Each fit saw 16,777,216 training targets. Lower values are better. PPL is byte perplexity.

| Query and coordinates | Wiki bits/byte | Wiki PPL | CRS bits/byte | CRS PPL |
|---|---:|---:|---:|---:|
| Dot, ordinary | 2.8323 | 7.12 | 3.9007 | 14.94 |
| Dot, whitened | 2.8632 | 7.28 | 3.9415 | 15.36 |
| Nonlinear, ordinary | 2.8675 | 7.30 | 3.9202 | 15.14 |
| Nonlinear, whitened | 2.9023 | 7.48 | 4.0027 | 16.03 |

Whitening increased WikiText loss by 0.03094 for dot and 0.03475 for the nonlinear query. An earlier validation-selected order-five byte count model on this exact full WikiText tape achieved 1.9595 bits per byte (3.89 PPL), with different storage and compute. These 39,756-parameter decoders are weak predictors at this scale.

![Learning curves and input participation ratios](curves.png)

The curves average the individual seeds’ byte perplexities. The table converts mean bits per byte to perplexity after averaging. These summaries differ slightly because exponentiation is nonlinear.

The initial parameter table spread from 10.27 to 30.01 effective dimensions on average under whitening. Compensation kept first-batch logits and all initial held group losses identical within query. The table reaching the decoder finished near 10.4 effective dimensions in all arms. The intervention changed optimization coordinates without adding capacity. No exact 129-byte training row appeared in either evaluation panel. Shorter shared strings remain possible.

## Claim boundary

This is a from-scratch joint pretraining comparison on previously opened text. A pretraining advantage requires a reproducible held prediction gain over matched dot with the decoder and embeddings learning together at equal exposure and update budget. Attributing it to whitening additionally requires a positive interaction. Here both lower bounds had to exceed 0.005 bits per byte at both budgets, with consistent positive seed signs. Neither requirement passed. A broader claim would require fresh independent confirmation, competitive baselines and comparable compute at the intended scale. The result concerns the query component alone.

[Method](METHOD.md) · [Aggregate trajectories, seeds and intervals](scores.json)

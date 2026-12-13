# What happens when every token keeps half its ordinary learning signal?

Keeping half the ordinary learning signal improved a fixed count blend in all 24 paired fits per scorer on 1,024 previously studied RFC abstracts. Dot blend perplexity fell from 123.89 to 122.52 and radial from 123.56 to 122.17. Standalone perplexity worsened from 156.54 to 160.24 and 160.03. The blend qualified for independent replication. Top-one improvement in the blend remains unresolved.

## Two jobs for one neural predictor

The model predicts the next token alone and as part of an equal blend with a table of counts. We gave the two training losses equal weight. Let p and c be the probabilities that the neural network and the table assign to the observed token. Direct training on the blend multiplies the ordinary gradient by p/(p+c). Adding half ordinary loss changes the coefficient to (1+p/(p+c))/2. Every target now keeps at least half the ordinary coefficient. For example, with p=0.1 and c=0.5 the coefficient rises from 1/6 to 7/12.

We compared this rule to ordinary training and to passing each coefficient to a different example in the same batch. The latter preserves the distribution of weights on its own trajectory. The table excludes each training fold when providing training probabilities. At evaluation we use the full table and separately calibrate each predictor on development data.

| Scorer | Training | Neural perplexity | Blend perplexity | Blend top one |
|---|---|---:|---:|---:|
| Dot | Ordinary | 156.54 | 123.89 | 15.08% |
| Dot | Half ordinary | 160.24 | 122.52 | 15.08% |
| Dot | Displaced | 156.96 | 124.03 | 15.07% |
| Radial | Ordinary | 156.54 | 123.56 | 15.09% |
| Radial | Half ordinary | 160.03 | 122.17 | 15.10% |
| Radial | Displaced | 156.92 | 123.71 | 15.08% |

## Where the gain comes at a cost

The blend saved 11.11 [7.69, 13.91] millinats per target for dot and 11.29 [8.33, 14.29] for radial versus ordinary training. It saved 12.28 [9.31, 14.98] and 12.46 [8.28, 15.80] versus displaced weighting. Log rank improved in all four comparisons. The neural model alone lost 23.34 [16.17, 31.14] and 22.00 [16.21, 28.97] versus ordinary. Standalone top-one accuracy fell under both scorers.

![Gradient weighting during training](anchor.png)

The standalone penalty exceeded the blend saving at the point estimates. Equal use of the two deployment modes would therefore worsen mean log loss on this panel. The [Lean proof](proof/README.md) bounds standalone regret by 1/28 nat per target for a freely chosen optimum with known probabilities and a fixed table. That optimum must save at least as much in the blend as it sacrifices alone. These networks share parameters across contexts, have finite training, and change table and calibration at deployment. The theorem gives no guarantee for the fitted models.

## Scope

There are 153,600 targets in each evaluation. Width 192, a three-position context and 4,096 updates were fixed. We crossed six starts with four orders and used 50,000 paired bootstrap draws over starts, orders and abstracts. The 36 comparisons share a Bonferroni adjustment. The panel was already open. These gains apply to both scorers under this deployment, with no evidence of a uniquely radial advantage.

[Protocol](PLAN.md) · [Scores](scores.csv) · [Paired tests](tests.csv) · [Decisions](decision.log) · [Independent audit](audit_gradient.log)

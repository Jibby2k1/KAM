# Does the weighting failure need an informative table?

Confidence weighting still hurt when every token had the same reference probability. On 153,600 targets from 1,024 previously studied RFC abstracts, standalone perplexity rose from 156.54 to 219.73 for dot and 219.17 for radial. Top-one accuracy changes stayed unresolved. Informative counts were unnecessary for this failure.

The reference assigned every token 1/2,046 during training. Each target’s gradient coefficient was p/(p+1/2,046), where p is the model’s current probability for the correct token. Lower confidence means a smaller training signal. The displaced control passes that coefficient to the next window at the same position. It preserves each batch’s weights on its own trajectory. Later gradients and weight scales can differ.

| Scorer and training | Neural perplexity | Top one | Perplexity after adding real counts |
|---|---:|---:|---:|
| Dot ordinary | 156.54 | 13.40% | 123.89 |
| Dot uniform weighting | 219.73 | 13.34% | 134.85 |
| Dot displaced | 157.92 | 13.34% | 124.31 |
| Radial ordinary | 156.54 | 13.42% | 123.56 |
| Radial uniform weighting | 219.17 | 13.35% | 134.27 |
| Radial displaced | 157.69 | 13.36% | 123.92 |

Compared with ordinary training, neural loss increased by 0.3390 [0.3228, 0.3550] nats per target for dot and 0.3365 [0.3177, 0.3575] for radial. Compared with displaced weighting the increases were 0.3303 [0.3139, 0.3460] and 0.3292 [0.3094, 0.3518]. Log rank also worsened. Both effects held under both scorers and both deployments. The training intervention affected all 24 paired fits per scorer in the same direction for loss. Top-one decisions were unresolved throughout.

At deployment we separately calibrated each component on development data and gave the neural model and real count table equal weight. This is a different reference from the uniform training rule. Even with that table, weighted training lost to ordinary training. The earlier real-count training rule had a larger standalone deficit. That comparison is exploratory and changes both the assignment and scale of the gradients.

![Training trajectories and loss components](uniform.png)

We froze width 192, three local positions, 4,096 updates, six starts and four orders. Each window contributes 150 targets. We used 50,000 paired bootstrap draws across starts, orders and documents, with Bonferroni adjustment across 36 comparisons. Negative savings in the test table mean the second arm lost. The report concerns small models and an opened source.

[Protocol](PLAN.md) · [Scores](scores.csv) · [All tests](tests.csv) · [Independent audit](audit_gradient.log) · [Decisions](decision.log)

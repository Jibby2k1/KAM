# Does the Fisher advantage survive on real text?

**Yes against Adam and the KL-matched gradient in this small query head.** All eight paired decoder seeds favored Fisher on held-out next-token loss at update 64 and on average across training. The final perplexity improvement over Adam was 0.20%. A gradient with one-time input whitening closed most of the gap. Fisher retained an advantage over whitening on average across the trajectory, but the final difference was uncertain.

![Learning curves and paired Fisher gains with 95% intervals](text.png)

## Next-token results

The experiment used 29,376 held-out target tokens from 459 FineWeb-Edu windows on 64 hosts. Each seed warmed a 631,038-parameter causal transformer from scratch, froze it, and fit a new 64-parameter retrieval query with 262,144 separate training targets. Only the new output query changed. All arms used the same frozen decoder, zero initial query, window order and training batches within a seed. The untouched decoder scored 3.712950 nats per token, perplexity 40.974.

| Method | Final NLL in nats | Final perplexity | Mean NLL, steps 1–64 | Loss saved per update | Held KL per update |
|---|---:|---:|---:|---:|---:|
| Fisher | 3.690992 | 40.085 | 3.691452 | 0.343 | 0.139 |
| Whitened gradient | 3.691255 | 40.095 | 3.692602 | 0.339 | 0.141 |
| Adam | 3.693034 | 40.167 | 3.695984 | 0.311 | 0.146 |
| Gradient | 3.693456 | 40.183 | 3.695730 | 0.305 | 0.147 |

The last two columns are millinats per held-out token per query update. All methods averaged 0.1451 millinats of training KL per step. The largest discrepancy from Adam across the 512 matched batches was 1.22 × 10⁻¹² nats or less. Held movement was measured independently. Fisher saved 21.958 [14.558, 29.573] millinats per token over the frozen decoder by the endpoint.

## Paired differences

Positive numbers mean that Fisher lowered loss. Brackets give pointwise 95% percentile intervals from 24,000 paired bootstrap draws resampling both decoder seeds and whole held hosts. The comparisons use millinats per token.

| Comparator | Fisher gain at step 64 | Fisher gain averaged over steps 1–64 | Seeds favoring Fisher, final / mean |
|---|---:|---:|---:|
| Adam | 2.042 [1.082, 3.040] | 4.532 [3.054, 6.125] | 8 of 8 / 8 of 8 |
| Gradient | 2.464 [0.616, 4.509] | 4.278 [2.054, 6.788] | 8 of 8 / 8 of 8 |
| Whitened gradient | 0.263 [−0.404, 0.937] | 1.150 [0.272, 2.072] | 6 of 8 / 8 of 8 |

All five prespecified primary lower limits exceeded zero. The whitening comparison was secondary. At step 8, Fisher had already saved 21.734 millinats relative to the frozen decoder. The whitened gradient had saved 18.752. At step 64 the latter had closed 89% of the gap between plain gradient and Fisher by point estimate. Resampling only seeds would put the endpoint interval against whitening just above zero [0.046, 0.460]. Variation across hosts matters for that conclusion.

## Scope and checks

Each query scores recent token types using the previous context of their most recent occurrence. We held the decoder's internal attention weights fixed. The Web evaluation panel had appeared in earlier studies, so this is an exploratory comparison on held-out data. It tests one small model, one learning rate and a short budget. The study equalized predictive movement on training batches. The extra Fisher solve costs compute, and these scores do not establish a wall-time advantage or a benefit for full-model training.

[Method and finite-step argument](METHOD.md) · [Aggregate curves, seed effects and sensitivity intervals](scores.json)

In the score file, NLL and loss curves are in nats. Savings, paired gaps, per-update savings, budgets and movement are in millinats per token. Numerical errors are in nats. The seed effects follow ascending order 5101–5108. The compressed loss and KL matched dense calculations on a controlled fixture. Every held step passed the first-variation identity and second-order bound. Independent reductions reproduced all fitted window orders, held denominators, four loss curves and seven paired intervals.

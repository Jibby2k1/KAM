# How much strict retrieval can common-bias removal repair?

For each complete MASH-QA twin, save the original two score vectors over the same candidate list. Set their midpoint to \`h=(s1+s2)/2\` and their difference to \`d=s1−s2\`. Subtract \`h\` from both vectors. The resulting scores \`d/2\` and \`−d/2\` achieve the largest possible minimum strict margin for any common additive key bias. If \`A\` and \`B\` are the exclusive support sets, that exact margin is \`(min d[A]−max d[B])/2\`. The projection uses no labels and scores the two questions together. It is an oracle diagnostic for ordinary single-query retrieval. [Checked optimal margin](../retrieval_twin_shared_bias_lean/README.md)

The original frozen rankings and complete midpoint rankings authenticate before the owner support keys. Exact dyadic arithmetic on the recorded scores preserves every true directional tie. On all 411 literal-test components no original strict success is lost.

| Frozen scoring rule | Original strict | Oracle strict | Wrong direction | Exact zero gap | Correct direction with original failure |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tuned hybrid | 29/411 (7.06%) | 211/411 (51.34%) | 199/411 | 1/411 | 182/411 |
| Rank 16, original supervision | 238/2,055 (11.58%) | 1,111/2,055 (54.06%) | 944/2,055 | 0/2,055 | 873/2,055 |
| Rank 16, permuted supervision | 211/2,055 (10.27%) | 1,095/2,055 (53.28%) | 960/2,055 | 0/2,055 | 884/2,055 |

The fitted rows count five seed presentations per component. Uncertainty uses paired source component and seed resampling. Among the learned scorer’s **1,817** original failures, **48.05%** are repairable by the paired construction and **51.95%** have the wrong direction. Its strict gain from balancing is **+42.48 [38.10, 46.86] percentage points**. The 54.06% oracle result exceeds hybrid by **+2.73 [−1.17, 6.62] points** and the position-matched permuted fit by **+0.78 [−2.38, 3.89] points**. The uncertainty in differences after the transformation leaves several possible explanations for the original differences.

Improved strict reversals do not ensure whole evidence sets make the ordinary shortlist. Learned ordinary complete@5 moves **19.51% → 17.27%**, a change of **−2.24 [−4.40, −0.10] points**. Its joint@5 moves **2.14% → 3.36%**, **+1.22 [−0.24, 2.77] points**. The separate literal validation cohort gives **12.77% → 55.56%** for learned strict, with a similar complete@5 loss. The primary role and verification stay separate.

## Replay

The [fixed protocol](stage-v1/PROSPECTIVE_E455.md) and [owner workflow](stage-v1/README.md) bind the full [original fit and rank](../mashqa_fixed_inventory_ranking/README.md). The package publishes [primary aggregate](receipts/grade-official-test.safe.json), [verification aggregate](receipts/grade-official-development.safe.json) and only the matching blind receipts. See the [generated verification](stage-v1/GENERATED_E455.safe.json) for exact tie and no-loss tests. The chart renders from the aggregate with \`python plot_midpoint.py\` from this directory. Pass an output path as the optional positional argument.

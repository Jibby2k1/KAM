# Which part of a vocabulary update transfers?

Matching each next token to its own context helped on new windows from the same source. On other sources, a step using the average gradient over all target pairings saved more loss. The reversal appeared in both decoder families on two sets of windows. Updating only mean token frequencies explained part of the cross-source gain. The larger contribution came from how the model’s existing predictions varied with context.

![Two disjoint window slices and both decoder families](parts.png)

## A result that survived a change of windows

The [training map](../gradient-map/README.md) revealed that a cyclic shift of targets sometimes transferred better than the original update. A single rotation might just be lucky. Here we remove the dependence on which rotation we picked. First average the gradients over all possible within-position assignments. Then normalize that average to the same length as the full gradient. This differs from averaging the effects of individually normalized steps.

| Decoder | Windows | Same source, correct minus averaged | Other sources, correct minus averaged |
|---|---|---:|---:|
| Dot | A | +0.736 | −0.238 |
| Dot | B | +0.897 | −0.227 |
| Radial | A | +0.744 | −0.240 |
| Radial | B | +0.911 | −0.226 |

Units are millinats saved per target. The cross-source advantage of averaging over assignments held for all nine starts in each row. On slice B the adjusted intervals for correct minus averaged were [−0.297, −0.157] for dot and [−0.297, −0.156] for radial. The two slices use different windows from the same five previously examined sources.

## What the update contains

For each prediction position, let $h$ be the final hidden state with a constant coordinate for bias, $y$ the one-hot target and $p$ the predicted probabilities. Average over donor windows. The negative gradient of next-token loss in the vocabulary layer splits exactly into three matrices.

$$
F = \underbrace{(\bar y-\bar p)\bar h^\top}_{M}
+ \underbrace{\operatorname{Cov}(y,h)}_{Y}
- \underbrace{\operatorname{Cov}(p,h)}_{Q}.
$$

Here covariance means the average centered outer product, using the population denominator. We then average the matrices across eight positions. M corrects an average frequency mismatch. Y captures which contexts accompany particular targets. Q captures how the model’s own predictions already vary with those contexts. Randomly reassigning targets within a position leaves M and Q intact. Averaging over the assignments cancels Y, giving $U=M-Q$. See the [worked proof](proof.md).

For dot on slice B, the marginal step M alone saved 0.073 millinats across sources. U saved 0.365, compared with 0.138 for the full step. For radial the corresponding figures were 0.063, 0.354 and 0.128. All three steps had length 0.01. The gap between U and M shows that an average frequency correction alone is insufficient to reproduce the effect.

## Does normalizing the step explain the reversal?

The actual dot difference on slice B was −0.227. We can account for it without giving the three components separate step lengths. Using the full step’s normalization, the Y term contributed −0.143 to the cross-source slope. Rescaling U to its own length contributed another −0.086 to the full-minus-averaged contrast. The difference in KL costs returned about 0.003. On the same source the Y term instead contributed +1.294. Rounding can affect sums.

In the [summary](summary.csv), F, S, U, M, Y and Q denote individually normalized steps, where S is the single cyclic shift and the Q column uses the negative covariance direction. Mpart, Ypart and minusQpart use the full step’s normalization and add to its first-order prediction. For the full-minus-averaged contrast, add Ypart and renorm and subtract kl_diff.

## What remains open

This is a local effect on frozen features. The experiment leaves open whether the averaged step mainly softens overconfident predictions, whether one donor drives the result, and whether repeated updates help. It establishes neither a pretraining improvement nor a KAM advantage.

The [protocol](PLAN.md) uses the final checkpoint from the same 18 runs. Each donor contributes 128 windows. Each evaluation source contributes a distinct 256. Slice B moves to the adjacent nonoverlapping windows on each side. We average the five diagonal or twenty off-diagonal pairs, resampling paired starts and evaluation blocks within each target, conditional on the donor samples. Intervals use 180,000 draws and Bonferroni correction over 32 contrasts. These are exploratory because the original result motivated the question. The [tests](tests.csv) name F minus U as FU, the cyclic shift minus U as SU, U minus M as UM, and the slope contribution under full normalization as Ypart.

[Independent checks](independent.log) · [Exhaustive small examples](exact.py) · [Norms](norms.csv). Replays require private data and checkpoints.

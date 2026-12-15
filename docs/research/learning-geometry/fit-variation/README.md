# Why the attention fit lost on other windows

We asked a linear query map with a bias to imitate the first learned correction. Ordinary least squares treats every query direction equally. The alternative gives more weight to directions that change which keys receive attention. That second method fit its examples better. On other windows it usually did worse.

![Attention KL and its exact decomposition](spread.png)

## Same rows, different grouping

We used the same 3,600 examples twice. Each example is the query at a prefix of 10, 20, …, 150 tokens. First split them into 15 groups of 16 windows each. Then form 15 groups with one prefix from each of 240 windows. Every group still has 240 examples and exactly 16 of each length. We also fitted all 3,600 together. All fits were evaluated on the same 1,920 prefixes from 128 separate windows.

| Examples per fit | Ordinary | Attention | Attention minus ordinary, adjusted 95% |
|---|---:|---:|---:|
| 16 windows × 15 prefixes | 293.49 | 331.29 | +37.80 [36.04, 39.55] |
| 240 windows × 1 prefix | 291.71 | 328.27 | +36.56 [34.53, 38.58] |
| 240 windows × 15 prefixes | 248.36 | 248.10 | −0.26 [−0.87, 0.29] |

Units are **trillionths of a nat** of divergence from the original attention distribution. Lower is better. The first two rows average losses over individual fits. Spreading examples across more windows narrowed the penalty by 1.24 [0.09, 2.43]. Using all positions from the same 240 windows narrowed it by a further 36.82 [34.71, 38.98]. The final difference is unresolved. This comparison changes both sample size and coverage of positions per window.

There was some information in the weighting. Using each window's own attention covariance beat borrowing another window's covariance at the same position in all three settings. Giving every visible key equal weight beat actual attention for the small fits but lost by 0.27 [0.14, 0.43] in the large fit. This narrow advantage does not establish that attention weighting beats ordinary regression.

## The cost of fitting on a small sample

Here is a way to separate the typical map from variation across maps. Keep one evaluation prefix fixed. Call its original attention p. Fit 15 affine maps on different groups. Each produces a distribution qᵢ. Average the matrices and biases first, then compute the attention g. Because the keys are fixed, the scores average exactly. Applying softmax gives the normalized geometric mean of the qᵢ.

    average KL(p ‖ qᵢ) = KL(p ‖ g) + average KL(g ‖ qᵢ).

To see why, write log g as the average of log qᵢ plus a constant shared by all keys. Subtract KL(p ‖ g) from the left. The remaining expression is just that constant since p sums to one. Replacing p with g gives the same constant. Each term on the right is nonnegative.

For the 16-window fits the two averaged maps scored **248.80 and 248.91**. The costs of variation were **44.70 and 82.38**. Subtracting them accounts for 37.68 of the 37.80 gap, or 99.7%. This is an exact accounting on these fits. It leaves open why the fitted maps fluctuate more. Averaging uses information from all 15 groups.

[Lean statements](Pool.lean) · [Axiom audit](Pool.log). Lean checks the two identities conditional on the common log offset and nonnegativity for positive normalized distributions. The affine-to-geometric-mean step above is algebra. We also evaluated KL from the averaged map to each individual fit directly. Both sides agreed within 10⁻²¹ nats across all 128 start, method and grouping combinations.

## Did it affect the next token?

As a descriptive follow-up, we ran the decoder with each pooled or averaged map in the first head. Keeping the original curve instead of zeroing that head's correction saved 0.522 millionths of a nat per token. The pooled ordinary and attention fits retained 98.3% and 98.6% of that tiny mean saving respectively. Their difference was only 0.0018 millionths of a nat. These ratios compare means. This is far too early to infer a useful training advantage. The [512-update study](../affine-query/) intervened in both blocks and used different panels, so the studies cannot establish a time trend.

## Scope and checks

CPU experiment after one readout update in the first block. We copied that block's readout into an otherwise initial decoder and changed its first head only. The second block retained its zero readout. Each start used 32 windows for the gradient. We excluded the first 64 windows of every start from the common evaluation pool. Windows were distinct by token array but may share source and wording. The chosen evaluation windows came from a previously used training corpus.

We checked the original small-fit replay for all 16 starts and the normal equations for the weighted regressions. We computed attention KL two ways, tested the grouped comparisons using two bootstrap implementations, verified decoder restoration and cross-checked next-token loss by log-sum-exp. The 12 planned comparisons used 100,000 paired draws across starts conditional on this fixed corpus and evaluation set, 95% Bonferroni intervals and 13 agreeing starts for a direction. The dispersion breakdown and token follow-up are descriptive.

[Attention scores](scores.csv) · [Tests](tests.csv) · [Dispersion](variation.csv) · [Next-token losses](prediction.csv) · [Plot](plot.py). In the first three files units are trillionths of a nat. Native in the fitting comparisons means attention weighting. In the token file native is the original curve, NLL is in nats and changes are in millionths. Positive changes mean higher loss.

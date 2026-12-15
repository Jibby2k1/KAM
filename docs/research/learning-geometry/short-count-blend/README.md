# A fixed blend beats both small predictors on four opened comparisons

The training-source test produced a clue. The tiny decoders struggled on familiar token pieces in unfamiliar pairs. We asked whether a table of short sequences could help. In these experiments it did, even when the table on its own made worse probability forecasts.

![Perplexity for the decoder, count table and their blend](blending.png)

## A worked example

Suppose a decoder gives the correct token a probability of 0.8 on the first example and 0.1 on the second. A count model gives 0.1 and 0.8. Each model has perplexity 1/√(0.8 × 0.1) ≈ 3.54. Averaging their probabilities gives 0.45 both times, for a perplexity of 2.22. If both made identical predictions, averaging would change nothing.

For each next token, let a and b be the two negative log probabilities. The equally weighted mixture loss is

    (a + b)/2 − log cosh((a − b)/2).

This follows by factoring the geometric mean out of the arithmetic mean of the two probabilities. The second term is the saving over the average loss. To beat the better fixed predictor, its mean must exceed half the absolute gap between the two mean losses. Each term in this calculation was checked against direct log-probability averaging.

## What changed?

We froze the [training crossover](../training-crossover/) decoders and used the same training windows for a count table. Each mixture includes 1,024 ACL abstracts and two copies of 1,536 windows from the listed collection. The table counts those slots once. The decoders saw four passes. For each evaluation window we predicted all 150 next tokens, with 512 windows per collection. The table never updates during evaluation.

A two-token history gives the counts for the next piece. With N total observations of a history and T distinct continuations, the interpolated Witten–Bell estimate for token y is

    (count(y after this history) + T × shorter-history probability of y) / (N + T).

Unseen contexts fall back to the shorter history. The final unigram estimate adds half a count to every piece. We never count transitions across windows. A second implementation independently reconstructed the probabilities assigned to targets and checked losses for every window at both depths.

| Training → test | Neural PPL | Count PPL | Blend PPL | Blend saving vs neural | Blend saving vs counts |
|---|---:|---:|---:|---:|---:|
| Reuters → Reuters | 32.31 | 24.20 | **19.73** | 0.493 [0.466, 0.522] | 0.204 [0.188, 0.220] |
| BillSum → BillSum | 15.03 | 12.64 | **10.62** | 0.347 [0.327, 0.368] | 0.174 [0.157, 0.191] |
| BillSum → Reuters | 259.40 | 354.12 | **181.35** | 0.358 [0.331, 0.386] | 0.669 [0.644, 0.691] |
| Reuters → BillSum | 2737.65 | 748.48 | **657.35** | 1.427 [1.358, 1.500] | 0.130 [0.103, 0.156] |

Savings are in nats per token. Each decoder was combined separately with the same count table. Perplexity exponentiates the average loss over the temporary linear and spline arms and three starts. We did not ensemble the six decoders. The two architecture-specific average blend losses were within 0.00031 nats per token of each other in every row.

## What this supports

The fixed blend improved the average loss over both ingredients in each of these four comparisons. It still struggled when the evaluation collection was absent from training. A table using just one previous piece lost to the neural average on both matched collections. Two previous pieces were enough to reverse those rankings. Exact local sequences appear to carry information these small fitted decoders used poorly.

This is a combined system with extra storage and prediction work. The standalone comparisons informed the follow-up, and the evaluation collections had already been inspected. No interpolation weight was fitted. The estimates use 20,000 paired draws over starts and windows with adjustment for eight contrasts. With three fits per architecture and possible dependence across windows, they do not establish performance on a new collection. This is evidence of complementary forecasts. It provides no specific advantage for spline training or evidence of improved pretraining in a single model.

[Per-branch losses and intervals](scores.csv) · [One- and two-token count scores and accuracy](counts.csv) · [Per-start savings](report.log) · [Figure code](plot.py). In the files wire denotes Reuters and bill denotes BillSum.

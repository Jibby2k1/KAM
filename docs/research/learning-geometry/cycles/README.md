# A loop in the scores rarely involved the best candidate

When we asked which token should come next, a small memory reader often preferred A to B, B to C and C to A. The disagreements were real. Resolving them improved prediction only slightly. A simpler product and an exact count adjustment both did better.

![Cycle frequency and held loss](cycles.png)

## Follow the arithmetic

Suppose the three directed gaps around A → B → C → A are 3, 2 and 1. Log odds from one positive probability vector would sum to zero around this loop because the log probabilities cancel. Here they add to 6. Subtract the average, 2, from every gap. The new gaps 1, 0 and −1 are consistent with token scores 1, 0 and 0. This is the unique closest set of consistent gaps under equal squared error. Individual token scores are unique up to a common offset.

[Five Lean proofs](Triangle.lean) verify the triangle criterion, reconstruction, residual and squared-error optimum. [Axiom audit](proof.log). The theorem concerns three candidates and squared error. It gives no guarantee of better prediction against a specific alternative.

For n candidates let S be a skew matrix of pair gaps. Set uᵢ to the mean of row i. The residual Rᵢⱼ = Sᵢⱼ − uᵢ + uⱼ has zero row sums because u sums to zero. Skew symmetry gives zero column sums too. Thus the inner product of R with any matrix of differences vᵢ−vⱼ vanishes. Expanding the squared error proves the same projection formula for a complete graph. This graph describes candidate comparisons, not the topology of a hidden-state manifold.

## Where the pair scores came from

Use the last 64 predictions per 129-symbol window. For every previous occurrence of the current symbol with a predecessor, take its following symbol as a possible continuation. The choice set contains all distinct continuations. No supplied answer pairs or edits. Each token has a unit-normalized vector of positive pointwise mutual information with its left and right neighbors in 16,384 Web training windows. Empty vectors stay zero.

For a past occurrence let x be cosine similarity between its predecessor and the current predecessor. Let aᵢ be similarity between its continuation and candidate i. With y = aᵢ−aⱼ the perpendicular two-bend score is

    (|x+y| − |x−y|)/2 = clip(y, −x, x)     for x ≥ 0.

Sum this over occurrences to get Sᵢⱼ. A product uses xy instead. Product scores always telescope because x stays fixed across candidates. The clip can break this property. A separate check with the first fitted two-bend head on edited training text, antisymmetrized and calibrated, changed full loss by less than 0.000001 nats per token relative to the fixed projection on both panels.

## Full-vocabulary test

All 2,046 symbols retain positive probability. Start with the training unigram plus half a count per symbol. WB1 mixes observed continuation counts with this prior, using the number of distinct observed continuations as the prior weight. Empty histories use the prior. WB2 repeats this interpolation with exact predecessor matches. Other models retain WB1's total mass on observed continuations and change only their relative probabilities by adding scaled scores to their log probabilities and normalizing within that group. One scalar per method minimizes log loss in [0,8] on 1,024 training windows. These windows contributed to the similarity statistics.

|Forecast|Web perplexity|JOSS perplexity|
|---|---:|---:|
|WB1|105.81|126.53|
|WB2|107.53|127.77|
|Contrast against most frequent continuation|104.85|125.21|
|Projected contrast|104.81|125.17|
|Product|103.98|124.28|
|Exact predecessor and continuation count adjustment|103.97|124.13|

The exact adjustment adds scaled matching counts to log probabilities. WB2 adds counts to probability mass. Their very different results show why the way evidence enters the forecast matters. These are small standalone memory models on previously examined panels. The Web panel has 98,304 targets from 384 hosts. JOSS has 164,288 from 227 papers. Only 10,947 and 15,759 targets respectively had two or more candidates and the correct symbol in memory. All other targets still count. No 32-symbol sequence overlapped across the three tapes in the input audit.

The registered rule required a gain of at least 2 millinats per total token against the most frequent reference, product and WB2 on both panels, with positive adjusted lower bounds. **Failed.** Savings over the most frequent reference were 0.352 [0.137, 0.569] and 0.314 [0.189, 0.440]. Projection lost 7.972 and 7.128 to product. Intervals resample whole hosts or papers with replacement in 20,000 paired draws and adjust across six primary tests. [All losses](scores.csv) · [Comparisons in nats](tests.csv). The WB1, count and random rows are secondary and use the same quantiles.

## Which loops matter?

Before projection, add the WB1 log probability difference to the scaled pair score. Count a loop only for a directed triangle with each gap above 1e−10. Among prefixes with at least three candidates, 31,064/34,459 Web and 44,983/51,694 JOSS prefixes had at least one. Only 962 and 1,150 had one involving the top projected candidate. Just 542 and 633 had one among the three leading candidates. The top-choice slices are exploratory. [Counts](frequency.csv) include raw scores without the prior and a 0.1 gap threshold. Many weak cycles can occur in a large candidate set. A nonzero loop sum can also occur without a ranking cycle.

The random reference control fixes the projected scale and selects a uniformly random column of S as the scores. The table reports expected log loss and its exponential. Averaging reference logits gives the projected logits. For any observed candidate the difference between mean reference loss and projected loss equals the average KL divergence from the projected conditional distribution to the reference distributions. This follows by cancelling the target term and averaging the log normalizers. We checked this identity on every eligible hit. The saving is guaranteed nonnegative for this control. It was only 0.346 and 0.197 millinats per full prediction.

An independent reconstruction checked 589 sampled positions including training, using explicit 2,046-way forecasts and least squares. Maximum log loss discrepancy was below 8e−15. Perturbing suffixes preserved the tested prefix features on 60 windows. [Aggregate check](verified.log). This diagnostic establishes neither a neural pretraining gain nor a causal effect of ranking cycles alone.

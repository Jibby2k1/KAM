# Can a late correction catch an early start?

[Interactive chapter](https://www.raulv.dev/KAM/bias.html) · [Original training experiment](../frequency.md) · [Two-passage test](../assignment/) · [Scorecard](../../../BENCHMARKS.md)

Give a language model a list of common tokens before its first training update. If it gets better, perhaps we could get the same result just by changing how much it likes each token at the end. **On the Web panel, even the best fixed correction chosen with all the answers could not close the gap.** On four smaller sites, a separate correction chosen with the answers beat the early start every time. These are limits for specific frozen predictors and texts.

![On Web a gap remains after calibration and hindsight. Across five panels allowing five separate hindsight tables changes the sign.](bias.svg)

## First, a comparison we could actually use

Take a model trained from its usual initialization and a model whose vocabulary bias started with centered log training counts. Freeze both after 216 updates. Give each the same chance to adjust its vocabulary bias using separate text. This changes the starting odds for each token in every passage. All other parameters stay fixed.

Each reader had three options. Leave the scores alone, add a single multiple of log training frequency, or fit one offset per token. Training the offset used 42,672 target positions on 480 hosts. Development used 14,651 positions on 164 other hosts. Every one of the 24 models chose a full vocabulary table, with a target distribution halfway between the empirical counts on the fit split and the reader's original mean probabilities. All choices were frozen before evaluating this experiment. The evaluation sources had already been examined in previous studies.

| Dot model | Web bits per byte | Web token perplexity | Four sites, bits per byte | Four sites, token perplexity |
|---|---:|---:|---:|---:|
| Usual start | 2.72833 | 276.61 | 2.78842 | 295.28 |
| Usual start plus calibration | 2.72371 | 273.99 | 2.78463 | 293.02 |
| Frequency start | 2.63570 | 228.54 | 2.68556 | 239.41 |
| Frequency start plus calibration | 2.63022 | 225.98 | 2.68234 | 237.86 |

Both models improved. Their gap changed little. After calibration the early start still saved **.09349** [.08971, .09740] bits per byte on Web and **.10228** [.09876, .10586] on the equal-weight average of Godot, OpenTelemetry, Electron and Creative Commons Open Source. The corresponding projected-hinge savings were .09348 and .10226. The hinge did not show a material advantage over dot. Perplexity is the exponential of mean token loss, with the four site losses weighted equally.

Calibration helped frequent tokens and could hurt others. On Web, the ordinarily initialized dot reader saved .01063 bits per byte from tokens seen at least five times during calibration fitting. The remaining tokens cost .00601 bits per byte, leaving .00462 of net savings. All three contributions use the full Web byte denominator. A separate descriptive control let the last token change the strength of a log-frequency correction. The improvement from training with the prior persisted. Either kind of correction cancels from [a two-passage assignment with a shared last token](../assignment/).

[Scores](scores.csv) · [Selection](choices.csv) · [Frequency bands](strata.csv) · [22 comparisons](contrasts.csv) · [Fit recipe](method.md)

## Now give the ordinary model the answers

A failed calibration strategy still leaves open the possibility that a different fixed table would work. To answer that, we let the ordinary model use evaluation outcomes directly. The frequency-trained model gets no calibration. We bound the lowest possible loss the ordinary model could achieve with any one constant per vocabulary entry, keeping the rest frozen. This is an intentionally optimistic comparison for the ordinary model. Its scores cannot be quoted as predictive performance on new data.

Positive numbers below mean that the unchanged frequency-trained reader wins. The figures are six-start means of approximate optima in bits per byte. The last column counts both heads over all starts using bounds on each individual difference.

| Which answers can shape the table? | Dot | Projected hinge | Early start wins |
|---|---:|---:|---:|
| Web only | +.06593 | +.06593 | 12/12 |
| Godot only | −.08064 | −.08066 | 0/12 |
| OpenTelemetry only | −.08379 | −.08381 | 0/12 |
| Electron only | −.13883 | −.13886 | 0/12 |
| Creative Commons Open Source only | −.06122 | −.06121 | 0/12 |
| Four projects together, one table | −.00775 | −.00777 | 2/12 |
| All five panels together, one table | +.05623 | +.05622 | 12/12 |
| All five panels together, five separate tables | −.01211 | −.01212 | 0/12 |

The two final rows use **exactly the same 201,024 target bytes**, each weighted equally. The difference is the number of available tables. Sharing a table cost the ordinary dot reader about .06834 bits per byte relative to five tables. The group-specific tables can absorb genuine differences in writing and chance fluctuations. The experiment does not separate those explanations. The pooled comparisons were added after seeing the contrast between Web and the individual projects. They weight original bytes, unlike the four-site average in the calibration study.

The two technical-only shared fits that favored the early start saved less than .002 bits per byte. All twelve Web comparisons left more than .05886 bits per byte in favor of the early start. The five-panel shared fits all left more than .04729. Those are bounds on the observed data. They do not measure population uncertainty.

## Why an optimizer stopping early cannot explain that result

Here is a way to prove a limit on the **best** adjustment without trusting an optimizer to find it. Imagine a table of proposed next-token probabilities, one row per prediction. Each row must sum to one. Each column must add up to the actual number of times that token occurred. The table can be fractional. For two observations, one of A and one of B, rows (.8, .2) and (.2, .8) satisfy both requirements.

Call the table $r$, the frozen logits $z_i(v)$ and the observed token $y_i$. For any bias $b$, let $q_{i,b}$ be the adjusted softmax. In nats, the total loss obeys

$$
L(b) = \\underbrace{\\sum_i H(r_i)+\\sum_{i,v}r_i(v)z_i(v)-\\sum_i z_i(y_i)}_{\\text{a number independent of }b}
+\\sum_i D_{\\rm KL}(r_i\\Vert q_{i,b}).
$$

Every added bias cancels from the first term because the column totals match. The remaining KL terms are nonnegative. So the first term is a lower bound for **every** vocabulary table. An explicit candidate provides an upper bound. Tokens absent from this sample require care. Their probabilities can approach zero even if a finite softmax cannot make them zero. The [proof of equal infima](bound/README.md) justifies restricting the upper candidate to observed tokens.

We constructed the fractional table in exact integer units, checked every row and column, and bounded the rounding of the entropy and loss calculations. The widest numerical interval for a difference was below .000085 bits per byte. All 84 independent estimates lay inside their respective enclosures. The [calibration proofs](fit/) and [bound proofs](bound/) cover the underlying mathematics. The finite logit arrays and numerical program were checked separately.

## Where information theory enters

For the same frozen logits and an exact fit to each group’s observed counts, the extra total log loss from replacing the separate optima with the shared one equals the sum of KL divergences from the local predictions to the shared predictions. The [sharing identity](bound/sharing/) includes the correction term needed when the group counts only approximately match. This quantity measures a difference between fitted predictions. It does not establish an increase in mutual information with the correct answer. In particular, the local fits had access to the answers.

## What this tells us about learning

This rules out a pure vocabulary intercept as an explanation of the Web advantage for these trained models. A change driven entirely by the last token could still matter. It takes a different experiment to test how well the models assign continuations to their histories. The [matched assignment experiment](../assignment/) left that improvement unresolved. There is no demonstrated long-range retrieval advantage or special benefit to nonlinear attention here.

[Individual numerical bounds](bounds.csv) · [Means and ranges](summary.csv) · [Integer endpoints](integers.csv) · [Numerical method](bound/NUMERICS.md) · [Run the aggregate checks](check.py)

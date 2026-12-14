# What can a second readout add?

A small extra output layer made predictions worse on scientific abstracts after four passes of training. We split its prediction into two vectors, applied each separately and scored the next token. On the original 256 abstracts, keeping just the part perpendicular to the old output layer turned the loss into a gain for both attention rules.

[Interactive example](https://www.raulv.dev/KAM/results.html#output-geometry) · [Scorecard](../../BENCHMARKS.md) · [Earlier timing experiment](https://www.raulv.dev/KAM/results.html#timing-check)

![Predictions after splitting a score change into two directions](geometry.png)

## A worked example

Let the old layer change three token scores along (1, −1, 0). A proposed edit (3, −1, −2) projects onto that line with coefficient (3 + 1) / 2 = 2. Its remainder is (1, 1, −2). The old layer can express 8/14 of the edit’s squared length. Yet if only tokens one and two are eligible, the remainder cannot change their odds at all. That is why we test the finite change in prediction loss.

In the model, center each column of the frozen 2,046 by 192 output matrix across tokens and take an orthonormal basis Q by double precision QR. For a centered score edit d, the old layer’s part is QQᵀd. Score d − QQᵀd separately. The span describes scores available to an unrestricted hidden vector. Layer normalization can restrict reachable states. The split precedes the following protection step.

Only tokens absent from the current causal prefix are eligible. Subtract the change in log partition within that set from every eligible edit. This keeps their total mass and each familiar token’s probability fixed. For eligible target y, saving in nats is d[y] − log E[exp(d)] under base probabilities conditional on that set. The initial slope is d[y] − E[d] and the negative second derivative at zero is Var(d). Familiar targets contribute zero. Slopes add across components. Finite savings generally do not.

## Controls and interpretation

We replayed the same 16 starts per attention rule. Four passes used 512 base updates with 32 windows of 150 targets each per update. A delayed rank-16 conditional readout added 35,808 parameters. At each endpoint the base is frozen for the score intervention. Each original panel has 256 windows of 150 targets. Wire news, bills and books are descriptive comparisons. On news and bills retaining the full edit worked better. The plotted benefit depends on the source.

* **Span control.** Shuffle token rows within bands of 32 ordered by training frequency. Compare the sham remainder at its own length and rescaled to the true remainder’s Euclidean length for each prefix. The projected share rose from about 64% to 76% on abstracts between passes two and four. Growth beyond the shuffled control was inconclusive.
* **Confidence control.** Project the edit onto base scores using conditional covariance. This isolates local temperature changes, with a shuffled score control matched in conditional variance. Removing that component saved 1.67 [−0.51, 3.77] and 1.20 [−1.02, 3.34] millinats per target against base for dot and radial. Neither cleared zero. The two projection methods were evaluated in separate test families.
* **Inference.** Each original study used 100,000 paired resamples crossing starts with abstract windows. Percentile tails were 0.025/14 per side within each study. A positive decision also required at least 13 of 16 favorable starts and a positive estimate after every single window deletion. These panels were used for discovery.

[Span derivation and Lean audit](span.md) · [Fisher derivation and Lean audit](fisher.md) · [Plot source](plot.py)

The [span](span.csv) and [confidence](fisher.csv) tables report mean per-prefix squared fraction and shuffled reference, then savings, initial slope and variance by arm. Matched denotes the rescaled sham. Beta is the confidence coefficient and inverted records order reversal. [Span tests](span-tests.csv) and [confidence tests](fisher-tests.csv) use fractions and nats per target. Positive savings favor the intervention.

## Independent check on new papers

The rule and decision thresholds were fixed before scoring. The Europe PMC screen retained 119 of up to 256 works after excluding earlier works, repeated spans and related records. We verified zero shared 16-piece spans against the screened historical inventory. Shorter matches remain. Six familiar journals contributed 3 to 38 works each, and 114 works shared an author key with the earlier frame. The result concerns new papers in that frame.

On 17,850 next-token targets at pass four, the perpendicular edit saved 9.29 [7.11, 11.46] millinats per target against dot’s base and 9.28 [7.06, 11.50] against radial’s. Against the full edit it saved 27.28 and 28.24 respectively. Against the length-matched sham it saved 17.44 and 17.83. All six comparisons passed in every start and survived every work and journal deletion. The seventh comparison, radial’s gain minus dot’s, was −0.009 [−0.502, 0.519]. The evidence supports a shared readout correction. It leaves any advantage specific to radial attention unresolved.

[Metrics](confirmation.csv) average over 16 starts. Perplexity is exp(mean NLL). [Paired comparisons](confirmation-tests.csv) use 100,000 paired start and work resamples, 0.025/7 tails and the same sign and deletion thresholds. The journal rows resample journals instead of works, with work weighting. The equal column gives the equally weighted group estimate. Six clusters limit inference. We verified the original development arrays in all 32 replays. The proof covers the decomposition, while the improvement is empirical.

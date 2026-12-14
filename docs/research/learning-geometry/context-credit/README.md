# What does a complementary output layer learn?

[Interactive example](https://www.raulv.dev/KAM/results.html#context-credit) · [Previous new-paper test](../output-geometry/README.md) · [Scorecard](../../BENCHMARKS.md)

The [earlier projection](../output-geometry/span.md) removes changes in scores that an unrestricted hidden vector could already express through the frozen vocabulary matrix. Here we ask why the remaining change helps. These diagnostics revisit 256 development abstracts, each with 150 next-token targets. Each comparison uses 16 paired starts per attention rule. All gains include the zeros for tokens already present in the prefix. One millinat is 0.001 nats of log loss saved per target.

![Learning trajectories and context controls](context.png)

## Why shrinking fails

Suppose we can turn the original extra prediction up or down with one multiplier t ≥ 0. The slope of its log-score gain at zero is the true token's proposed score change minus the average change predicted by the base model, conditional on eligible tokens. Its derivative decreases because the second derivative is minus a variance. On these abstracts every fit had a negative initial slope. Even choosing the best nonnegative multiplier in hindsight gives zero gain. Keeping the perpendicular direction instead saved 8.64 and 8.52 millinats for dot and radial. Shrinking the original vector to exactly the same length for each prefix **lost** 6.70 and 7.11. Arbitrary learned multipliers for individual contexts remain open.

[Scalar proof and assumptions](tangent.md) · [Sampled curves](curves.csv) · [Bounds](shrink-scores.csv) · [Tests](shrink-tests.csv)

## What changed during training?

Freeze the base model after four passes. Start the rank-16 readout from its earlier online checkpoint after three passes. Update it on the last 128 training batches. The zero on the figure is the start of this last stage. The readout has already learned.

* Fitting normally and projecting when scoring grew the benefit by 1.40 [1.02, 1.80] and 1.47 [1.08, 1.86] millinats. Growth beyond a frequency-shuffled projection with matched length was 0.85 [0.49, 1.19] and 0.94 [0.60, 1.28].
* Enforcing the constraint during fitting peaked at the 32-update observation. By update 128 it trailed projection after fitting in every start. Both approaches improved over base. The controls use the same training steps and tensors. Their computational costs can differ.
* Swapping the input and output factors after orthogonal alignment gave the output factor more credit on average. The factors interacted. The ranking failed the full set of controls using native coordinates and a replica trained in reverse batch order. We cannot assign the improvement to one factor.

For a swap, write O for the ordinarily trained factor and P for its partner. The first letter denotes the input factor. Input credit averages OO − PO and OP − PP. Output credit averages OO − OP and PO − PP. They sum to OO − PP. This symmetric accounting depends on the coordinates used to match factors.

[Checkpoints](times.csv) · [Constraint](constraint-scores.csv) and [tests](constraint-tests.csv) · [Swaps](factors-scores.csv) and [tests](factors-tests.csv) · [Alignment](alignment.csv)

## What can static prediction changes explain?

We kept the mask and base scores specific to each prefix and varied the extra edit alone. Averaging training edits globally or separately by token position gave small savings. A conditional bias per vocabulary ID or per group of 32 IDs ordered by training frequency also recovered little. These two bias controls have fewer parameters and were trained from zero on the final 128 batches. Against the position mean the dynamic readout saved 8.30 [6.81, 9.88] and 8.10 [6.64, 9.61] millinats. The four controls all lost in all 16 starts for both rules.

[Static controls](static-scores.csv) · [Tests](static-tests.csv)

## Why random swaps can mislead

Consider two donors giving opposite forecasts of 75% and 25% for token A. A random donor has expected log loss −(log 0.75 + log 0.25)/2 ≈ 0.837. Averaging their logits first gives equal probabilities and loss log 2 ≈ 0.693. Averaging wins even if the two forecasts are uninformative. More generally, the difference is the average KL divergence from the distribution produced by the mean logits to each donor distribution.

Fix a recipient’s base, allowed tokens and target. Let p be the recipient’s conditional distribution with the average donor edit. Replace that edit by its own, adding a score vector d and producing distribution q. For an eligible target y, the exact log-score gain is

    d[y] − E_p[d] − KL(p ‖ q).

The first two terms measure how strongly the change favors the true next token relative to the comparator’s expectation. The last term is always a cost. This is why moving in a favorable direction may still lose if the step is too large. We average these terms with zero contribution on ineligible targets.

[Derivation and ten Lean theorems](credit.md) · [Figure source](plot.py)

### Direction or length?

We paired the 256 works at random. For each token position we subtracted the position-specific training mean from the edit, exchanged directions or lengths between paired papers and restored the mean. We held the recipient's base model and prefix mask fixed. The numbers below are millinats saved per target relative to base.

| Direction | Length | Dot | Radial |
|---|---|---:|---:|
| Own | Own | 8.64 | 8.52 |
| Own | Other paper | 8.24 | 8.11 |
| Other paper | Own | −3.96 | −3.99 |
| Other paper | Other paper | −4.08 | −4.09 |

Exchanging the length cost 0.40 and 0.41. Keeping the direction instead of the length saved 12.20 [10.58, 13.79] and 12.10 [10.51, 13.72]. For dot, the intact change beat a complete swap by 12.72, consisting of 24.93 in centered target alignment minus 12.21 in KL cost. Direction here is a vector of relative scores across the vocabulary. These results do not identify the content of a particular vector.

[Pair exchanges](swapctx-scores.csv) · [Tests](swapctx-tests.csv)

### Uncertainty and scope

The paired bootstrap crosses training starts with whole papers, intact pairs for exchanges or four-paper blocks for the donor mean comparison. We used 100,000 resamples per test family. The two-sided percentile tails are 0.025 divided by the number of comparisons in that family, with both attention rules counted. The families contain 10 scale, 8 constraint, 20 checkpoint and factor, 10 static, 10 pair and 4 donor contrasts. We required consistent signs in at least 13 of 16 starts and after every single group deletion. The adjustments apply within each family. These development analyses reuse the same works and one partition per swap design. They cannot establish that a particular hidden feature encodes meaning.

### How much of the apparent advantage comes from donor disagreement?

We formed 64 groups of four papers. For each recipient, we scored each of the other three at the same position and also scored their average edit. Against an individual donor chosen uniformly, the own change won by 12.82 and 12.70 millinats. Averaging the donors erased 3.88 and 3.87 millinats of that advantage. The remaining gain was **8.94 [7.69, 10.19] and 8.84 [7.63, 10.04]**. We checked the exact identities for every prediction.

For dot, 234,517 of 455,280 eligible target and start combinations improved over the mean. For radial, 234,658 improved. Each model improved the average score of 235 of 256 papers and all 64 groups after averaging starts. The two counts of 235 need not refer to the same papers. The direction of individual token changes alone misses how much probability each change adds or removes.

[Donor scores](donormean-scores.csv) · [Denominators](donormean-counts.csv) · [Tests](donormean-tests.csv)

## Held test on other journals

We froze the original post-fit rule, data gates and scoring plan. Only the rule from the [previous experiment](../output-geometry/README.md) entered this test. The context swaps, learning trajectories and factor comparisons above remain development evidence.

We requested the first page of up to 64 open-access MED records from [Europe PMC](https://europepmc.org/) per preselected ISSN for January through March 2025. Forty queries yielded one empty page and one print/electronic alias pair. We screened English CC BY abstracts, journal identities, prior works, titles, available author keys, internal duplication and historical overlap. Independent reconstruction and ordered replay yielded 294 works in 38 new journal clusters, capped at eight per cluster. We found no 16-piece matches in 335,125 historical reference rows. Shorter overlaps remained. Each work provided one central 151-piece crop and 150 predictions. The frame is a convenience sample with 255 March papers. It does not establish publisher independence, temporal extrapolation or absence of all exposure.

| Attention | Base perplexity | Full edit | Matched shuffle | Perpendicular | Savings vs base in millinats |
|---|---:|---:|---:|---:|---:|
| Dot | 181.58 | 185.32 | 183.24 | 179.96 | 8.93 [7.46, 10.41] |
| Radial | 181.71 | 185.60 | 183.43 | 180.10 | 8.90 [7.45, 10.38] |

Both rules passed the three comparisons, with all 16 starts favorable. The gain difference, radial minus dot, was −0.023 [−0.449, 0.401] millinats per target. This test supports transfer of the readout correction to these new journals. It cannot establish a specific benefit for radial attention.

The primary paired bootstrap crossed starts with intact journals in 100,000 draws, weighting works equally and using 0.025/7 percentile tails. The rule required a clear interval, 13 of 16 signs, every journal deletion and the equal-journal estimate to agree. Equal-journal savings against base were 8.84 and 8.82. Work resampling was a sensitivity check. Original reference arrays matched for every fit. All scores are aggregates.

[Journal metrics](journals-scores.csv) · [Seven tests and sensitivities](journals-tests.csv)

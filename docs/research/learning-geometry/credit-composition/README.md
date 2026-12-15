# A gain that changes sign when the examples change

[Interactive example](https://www.raulv.dev/KAM/results.html#credit-composition) · [Training comparison](adaptation.csv) · [Adjusted estimates](tests.csv)

We gave a short predictor larger updates for surprising next tokens. It improved on both outside publishers and lost ground on its original source. **A change in which examples were common explains much of the reversal.** When outside text gets the same proportions of surprises as the adaptation source, none of the eight adjusted intervals establishes a positive gain.

![Target fractions and loss changes across five bins](composition.png)

Each lower point compares two training rules for the same spline. Positive means surprise weighting saved log loss. In all twelve combinations of two architectures, two training sources and three evaluations, the first two bin means were negative and the last three positive. Four nats is a bin boundary. The data do not establish a universal threshold.

## How the experiment works

Start with the [taught two-token predictors](../learned-addresses/). In a [previous intervention](../credit-ranking/), a decoder helped assign learning weights. Here the weights depend only on counts and ranks. Estimate the probability of token y after v using the original training windows. If v has n outgoing transitions and m distinct successors, use (count(v,y) + m × unigram(y)) / (n + m). The unigram uses add-one smoothing over 2,046 tokens. Use the unigram directly for unseen v. Surprise is minus the natural log of this probability.

Within a batch, rank the targets following the same v by increasing surprise. For zero-based rank i among N targets, assign weight 1 + 0.75(2i+1−N)/N. The weights average one and stay between 0.25 and 1.75. Groups of one keep weight one. Compare ordinary training and a random assignment of identical weights. Use 512 additional disjoint windows per source, four per batch, 128 AdamW updates at 0.001, three starts, two architectures, 24 new fits plus replayed ordinary controls. The short head sees two tokens. At evaluation average its probability with a frozen decoder's, averaging loss across two decoder partners. The labels used to measure surprise are known during training and retrospective analysis only.

Across eight outside comparisons this rule saved 7.93–12.10 millinats per target against ordinary training and 8.32–12.22 against randomized weights. All corresponding adjusted intervals excluded zero. On Reuters, the spline paid 8.24 millinats and the additive model paid 7.88. The spline also paid 1.38 on BillSum. The additive cost there was unresolved. The rule failed the advancement test.

## Hold the mix fixed

Call the source share in each bin s and the outside share t. Let a and b be the respective savings within that bin. Add this identity across bins.

    t b − s a = (t − s) b + s (b − a)

The first term changes the frequencies while holding outside gains fixed. The second changes the gains at source frequencies. This is one choice of reference. [Lean identities](Composition.lean) · [Axiom audit](Composition.log).

| Spline evaluation | Observed outside gain | Outside gain at source frequencies | Change due to frequencies |
|---|---:|---:|---:|
| Reuters → rOpenSci | +7.93 | −3.52 [−6.45, −1.11] | +11.45 |
| Reuters → Carpentries | +8.74 | −3.47 [−5.80, −1.32] | +12.22 |
| BillSum → rOpenSci | +11.94 | +1.24 [−0.41, 2.72] | +10.70 |
| BillSum → Carpentries | +10.99 | +0.08 [−1.40, 1.74] | +10.91 |

For Reuters → rOpenSci, moving from the original Reuters result of −8.24 to −3.52 leaves a real difference of +4.72 [0.77, 7.85] even at fixed frequencies. Composition alone is incomplete. The remaining difference is too small to produce a positive standardized gain. Both original panels have about 38% of targets at four nats or above. Outside text has about 72–73%.

## What if the tokens are identical?

Matching the previous token and target retains only a subset. Matching the two-token prefix and target leaves 315–443 distinct shared triples, covering 2.2–3.5% of source targets and 3.9–6.7% outside. On each such triple the short predictor's gain in isolation is identical across publishers. The mixture can differ because the long decoder assigns different probabilities. At identical triple frequencies the outside mixture effect was less favorable in all eight comparisons. This slice is too small and selective to explain the full result.

## Inference and limits

Each window contributes 149 predictions. Reuters, BillSum, rOpenSci and Carpentries have 256, 256, 89 and 88 windows in 256, 248, 74 and 58 resampling groups. We used 20,000 paired draws of starts and groups. Training contrasts adjust for 36 tests. Composition contrasts adjust for 32, holding the empirical source frequencies fixed and independently resampling the collections. The bins were fixed before this breakdown on previously examined outcomes. A separate count implementation reproduced the five-bin calculation. Finer widths down to 0.125 nats below eight preserved the direction of the standardized estimates at the finest resolution. Exact matches and sensitivity checks are descriptive. The eight comparisons share two outside publishers. This evidence concerns adaptation and gives no unique advantage to a spline or proof of improvement on fresh data.

[Bin means](bins.csv) · [Exact matches](exact.csv) · [Sensitivity](sensitivity.csv) · [Figure script](plot.py). Wire means Reuters, bill means BillSum. D is additive and S spline. C is surprise weighting, X random and O ordinary. In tests.csv, fixed denotes the reweighted outside gain and within denotes fixed minus original source gain.

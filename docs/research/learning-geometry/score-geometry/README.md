# A full decoder exposes the limit of a shared vocabulary correction

**Removing the average change in scores helped all six means relative to ordinary adaptation. The full correction missed the planned requirement for clear gains on all four outside comparisons.** BillSum → Swift saved 7.83 millinats per target but the adjusted interval included zero. With a small two-block decoder, the source of adaptation mattered more than the vocabulary adjustment. There was no KAM vs dot contest here.

![Complete decoder results](decoder.png)

|Adaptation → evaluation|Full correction vs ordinary|Half correction vs ordinary|Full correction vs skipping adaptation|
|---|---:|---:|---:|
|Reuters → Reuters|2.35|1.86|7.68|
|Reuters → Swift|7.31|4.50|14.98|
|Reuters → Julia|6.60|4.15|33.47|
|BillSum → BillSum|2.51|2.51|11.74|
|BillSum → Swift|7.83|5.53|−66.41|
|BillSum → Julia|12.30|7.76|−54.23|

Higher savings mean lower log loss. All entries are millinats per token. Every comparison uses the same source-specific starting checkpoint for the corresponding fit. Differences between rows also include differences between pretrained models. This design cannot isolate an effect of the adaptation corpus across rows.

**Example.** On Swift, BillSum-trained perplexity started at 334.96. Ordinary adaptation raised it to 360.77. Correction brought it down to 357.96. A penalty on every prediction did better at 347.73 but still trailed the untouched model. Both forms of regularization retained access to the initial distributions during training. The shared penalty failed its outside criterion on both Reuters transfers. Pointwise KL saved 36.81 and 37.29 millinats relative to ordinary on BillSum → Swift and Julia, compared with 4.52 and 5.72 from the shared penalty.

## What we can establish mathematically

![KL cost of the edit](curve.png)

At any strength t, the prediction improvement equals the initial linear benefit multiplied by t, less the KL divergence paid for changing the forecast. In BillSum → Swift the full edit gained 14.25 millinats in the linear term and paid 6.42, leaving 7.83. A useful initial direction can still become expensive at larger steps.

Cross entropy is convex in the logits. A half edit therefore saves at least half of the full edit's gain for the same target. This is an exact same-data result. It makes no claim about unseen texts. [Proof and interpretation](PROOF.md) connects the finite softmax formula to the mean-loss guarantee. Four Lean files check 16 results, with warnings treated as errors and only standard axioms reported.

## Did half correction solve the problem?

In the separately specified curve analysis all six half-correction gains over ordinary training had positive simultaneous lower bounds, including BillSum → Swift at 5.53 [0.46, 9.22]. The full edit saved more on that comparison on average. Separate intervals do not establish superiority of the half edit. The large deficit vs no adaptation remains.

The borderline conclusion depends on which tests are counted. A retrospective sensitivity check combined the 66 main and 14 curve comparisons. The original 50,000 draws gave a BillSum → Swift half-edit lower endpoint of +0.034 millinats. [One million group draws with exact weighting over all 27 ordered bootstrap start samples](precision.log) gave −0.040 for the combined threshold and +0.447 for the 14-test threshold. The estimated probability of a nonpositive bootstrap effect was 0.000367 with simulation standard error 0.000004. This is resampling precision conditional on a small number of fits, not the probability the scientific claim is false. Keep the primary failure and treat half correction as exploratory.

All 24 ordinary fits replayed with matching parameter hashes. Direct half-step evaluations checked the KL identity and the chord inequality on 1,584,000 target evaluations across models, including repeated texts. Two complete three-arm replays matched all stored arrays exactly. The four collections are opened. This is adaptation of 635,742-parameter dot decoders. It is not evidence for a spline-specific advantage or an improvement in pretraining from scratch.

## What was measured?

[Try the worked example](https://www.raulv.dev/KAM/results.html#step-cost) · [Full decoder scores](scores.csv) · [66 main comparisons](tests.csv) · [Curve data](curve-scores.csv) · [14 curve comparisons](curve-tests.csv)

We updated every parameter of a two-block decoder with 96 hidden units, three attention heads and a 2,046-token vocabulary. Each starting checkpoint had previously seen a mix of abstracts and one source, either news or legislative summaries. Both training histories used dot attention at evaluation. One had an early temporary affine path and the other had a temporary spline path. We average them equally. Each of three starts and two histories was adapted independently to each of two disjoint halves of its source. Each fit used 64 AdamW updates, four windows per update and learning rate 0.0002. Each window supplies 150 targets. The previous [short-head experiment](../credit-replica/) used 149 and mixed two predictors.

Ordinary adaptation uses next-token loss. Pointwise training also penalizes KL from the starting probabilities to the adapted probabilities at each prefix. The shared penalty instead adds the batch mean score change to each starting score vector and penalizes the resulting divergence. Both coefficients are one. The fixed correction subtracts the mean change per vocabulary token over all adaptation contexts from ordinary scores. The scale reference multiplies the initial scores by one scalar fitted to approximate the remaining logit change in the local softmax probability metric.

See [text sources and provenance](../credit-replica/#text-sources). The earlier source panels contain 256 windows each. Swift contributed 128 proposals and Julia 56 blog posts. The panels have 256, 248, 69 and 35 groups respectively in Reuters, BillSum, Swift and Julia order. These are previously examined collections. All accuracy values are fractions. Loss is in nats, comparisons in millinats. Intervals use paired bootstrap resampling of starts and groups with 50,000 draws, averaging the two histories and fixed halves before resampling. Adjustment is within each test family. Three starts limit the precision of seed uncertainty. The proof is exact for fixed scores. Empirical intervals do not bound performance on new data.

### Rechecking the algebra

With Lean 4.23.0 and matching Mathlib already on LEAN_PATH, run the following from this directory.

```sh
export LEAN_PATH="$PWD:$LEAN_PATH"
lean -DwarningAsError=true -o Logit.olean Logit.lean
lean -DwarningAsError=true -o Segment.olean Segment.lean
lean -DwarningAsError=true Link.lean
lean -DwarningAsError=true Cost.lean
```

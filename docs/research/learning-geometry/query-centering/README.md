# Same predictor, different answers to a deletion test

Centering changed how the query coefficients developed during training. It failed to produce a meaningful prediction gain. The math also revealed a limitation of our previous interpretation. Two equivalent descriptions of a trained query can give opposite rankings after we delete the part labeled “correction.”

## Try the scalar example

Take two keys +1 and −1. With input x, let the final query be x + |x + 4|. For any fixed c the same function can be written

    (x + c) + (|(x + c) + (4 − c)| − c).

At x = −1 the full query is 2 for every c, so the positive key wins. Delete the second term and the query becomes −1 + c. Now the negative key wins at c = 0 and the positive one wins at c = 2. We changed our description of the predictor, and that changed what the deletion test removed. [Move the constant yourself](https://www.raulv.dev/KAM/results.html#query-centering).

## What holds in the decoder

For a query vector q, an offset b, linear projections V and W and any feature function φ, write

    centered(q) = q + W(φ(Vq + b) − μ).

Set q′ = q − Wμ and b′ = b + V(Wμ). Then Vq′ + b′ = Vq + b. The uncentered form q′ + Wφ(Vq′ + b′) is exactly the same predictor. The query projection has a bias and the feature map has an offset, so the transformation is available in the model we tested. It leaves keys and values alone. It requires a fixed μ. The reverse transformation uses the opposite shifts. Reflection, replacing φ by 2μ − φ, can be absorbed by negating W and adjusting the two biases as well.

Ordinary deletion leaves q in one form and q′ in the other. An alternative is to retain the mean correction from a fixed reference set. The change in that mean cancels the change in the query bias. This comparison still depends on the chosen reference. Equivalence of the full predictors says nothing about AdamW following the same path in both parameterizations.

[Five Lean statements](Gauge.lean) · [Axiom audit](Gauge.log). These algebraic identities use additive maps, cover both directions, reflection, the deletion discrepancy and cancellation of a constant in query differences. Only propositional extensionality appears in the audit.

## Training results

![Evolution of coefficient share and held prediction differences](centering.png)

We took the absolute values of two projections per plane and subtracted their initial means from the first batch of 32 training windows. The 192 values were then fixed. The reflected control reversed deviations around the same initial means. At initialization the output coefficients were zero, so all variants began with identical predictions. [How to measure the share devoted to addition](../paired-directions/).

| Initial projection | Block | Original at step 512 | Centered | Reflected |
|---|---|---:|---:|---:|
| Random perpendicular | 1 | 90.7% | 56.7% | 83.4% |
| Random perpendicular | 2 | 84.8% | 56.9% | 62.1% |
| Sum and difference | 1 | 90.9% | 56.5% | 83.5% |
| Sum and difference | 2 | 84.6% | 56.1% | 60.0% |

Centering lowered the share relative to the original in every registered comparison. Of all 16 geometry tests, 15 passed. Reflection versus centering in the second sum-and-difference block at step 512 remained uncertain. A coefficient share measures the weights, not the information carried by a feature.

Loss saved relative to each control, in millinats per target. Positive favors centering.

| Panel | Random vs original | Random vs dot | Sum/difference vs original | Sum/difference vs dot |
|---|---:|---:|---:|---:|
| Reuters | −0.65 | +0.64 | −0.65 | +0.68 |
| BillSum | −1.20 | +0.44 | −1.23 | +0.44 |
| Europe PMC | −0.11 | +0.26 | −0.19 | +0.25 |
| Kubernetes | +0.28 | −0.12 | +0.29 | −0.08 |

No cell met the five-millinat criterion against original, reflected and dot controls. BillSum got worse relative to original in 15 of 16 starts for both initializations. Comparing the centered models with their own ordinary deletion again gave favorable signs on familiar text and unfavorable signs elsewhere. The example above limits what that result can tell us about the useful part of the learned correction.

## Audit and scope

We verified 32 matched training bundles across 16 starts, 112 fits in all, 512 updates per fit. The 25 HPG L4 jobs used 604 GPU-seconds across Joel Harley (17) and SPS (8). All panels had been examined previously. The 32 prediction comparisons use 50,000 paired bootstrap draws of starts and journals, Kubernetes groups or historical windows. The 16 geometry comparisons use 100,000 draws of starts. Each family uses 95% Bonferroni adjustment and at least 13 agreeing starts. Prediction wins also required at least five millinats saved. The direction column records sign evidence alone.

We separately checked 384 double-precision CPU fixtures using the stored centered and reflected query parameters from six checkpoints, both initializations and all starts in an otherwise newly initialized decoder. Across three 50-position inputs per fixture, the largest full-model logit change after rewriting was 3.11 × 10⁻¹⁵. Deletion changed logits in every fixture after step zero. These checks verify the implementation in a controlled decoder. They do not measure the size of that discrepancy in the fully trained network.

[Loss, perplexity and accuracy](metrics.csv) · [Prediction tests](gates.csv) · [Geometry tests](geometry.csv) · [Trajectories](trajectory.csv) · [Equivalence checks](equivalence.csv) · [Plot](plot.py). CSV losses use nats. O and P denote the two initializations, N original, C centered, H reflected, D dot. Wire denotes Reuters and abstract denotes Europe PMC.

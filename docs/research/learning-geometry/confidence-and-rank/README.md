# How much of a prediction change is just confidence?

An attention adjustment changes the vocabulary logits. We ask how closely one scalar applied to all the original logits can imitate that change. The answer depends on which contexts enter the fit. Use a common training probe to choose the scalar, then freeze it before evaluating any other documents.

## What survived the correction?

The best global scale captured just 0.046% of the local squared predictive change averaged across models at either start. That number uses the predictive Fisher metric. A loss difference also depends on the observed target words. Removing the global scale left **95.9% to 96.8% of the original exposure gap** across the four comparisons. These are ratios of paired means. The positive residual criterion passed for all four comparisons, with positive differences for all 16 seeds in each case. The independent verifier reproduced all eight primary contrasts and intervals to within 2 × 10⁻¹⁵ nats.

![Changes in loss and log rank](gap.png)

Correct tokens rose in mean log rank on familiar texts and fell on excluded texts. The most probable word changed at roughly 0.38%–0.63% of positions. The absolute change in top-choice accuracy stayed below 0.02 percentage point on each of these aggregate panels. A single scale cannot reproduce the rank changes. This does not rule out varying confidence across contexts, identify the responsible circuits or show a gain over the original model.

### The same edit changes sign as the model trains

In a second experiment, we added 0.02 to every head’s log inverse temperature at evaluation. The average change **helped excluded documents after one training pass and hurt them by the third pass** in all four comparisons. The direction of the edit was fixed throughout. A larger gap between familiar and excluded texts from pass one to pass four passed all four adjusted tests, with positive differences in every paired seed.

| Source | Start | Excluded saving after pass 1 | Pass 2 | Pass 3 | Pass 4 | Growth of familiar minus excluded gap [adjusted 95%] |
|---|---|---:|---:|---:|---:|---:|
| Reuters | Dot | +0.130 | +0.036 | −0.117 | −0.252 | +0.574 [0.558, 0.588] |
| Reuters | Radial | +0.144 | +0.041 | −0.121 | −0.258 | +0.579 [0.557, 0.603] |
| BillSum | Dot | +0.084 | +0.024 | −0.088 | −0.160 | +0.371 [0.357, 0.385] |
| BillSum | Radial | +0.073 | +0.008 | −0.090 | −0.170 | +0.389 [0.366, 0.411] |

All values are millinats per target. The sign change is descriptive. We did not estimate an exact transition time. The first-to-fourth comparison combines changes in the learning rate, repeated exposure, optimizer state and model weights. It cannot isolate the cause of the change.

![Effect of a fixed edit over training](learning.png)

## How we measured the effect

These are small decoder experiments on previously examined document panels. The [exposure crossover](../exposure-crossover/) describes the two-layer architecture, the [Reuters-21578](https://kdd.ics.uci.edu/databases/reuters21578/reuters21578.html) and [BillSum](https://huggingface.co/datasets/FiscalNote/billsum/tree/3d8510441c06a3d9dfb32eb0d7f80151730bcc4f) training assignments, and the shared [ACL](https://aclanthology.org/) training source. We checked each training history against earlier runs. No document-level predictions or trained weights are published.

**Final checkpoint.** Each model selects the direction of six log inverse temperatures on the first 32 common training windows, with local predictive Fisher length 0.01 measured on 64. Forward differentiation through the full network gives the logit tangent. On the same 64 windows, we fit the one global multiplier above, then freeze it for every document. The attention edit and rank-preserving compensation use precisely the same edited logits. For each source, two 512-document panels exchange training roles. Each document contributes 150 next-token targets.

Our exposure gap is the average loss saving on familiar documents minus the saving on excluded documents. Each saving is original minus edited loss. The eight primary comparisons are the compensated gaps and excluded savings on both sources and both starting rules. Practical removal requires all eight intervals to lie within ±0.05 millinat per token. A positive residual requires all four gap lower limits to exceed +0.05 and at least 13 of 16 positive paired starts per case. A negative reversal uses the reflected rule. Remaining cases are unresolved. The tolerance is a study choice, not a universal threshold.

**Learning trajectory.** In the second experiment we fix the edit at +0.02 in every head’s log inverse temperature. That multiplies attention scores by approximately 1.0202. We refit only the descriptive output projection on the common probe at each checkpoint. We use the first 128 documents in each fixed cohort at initialization and after one through four full passes. We test the difference in the attention gap between passes four and one. A growth finding requires four positive lower bounds and at least 13 positive seeds per case. The intervening checkpoints are descriptive. The smaller panels and different intervention prevent a direct numerical comparison with the first experiment.

Both studies use 100,000 shared resamples of the 16 paired starts, conditional on the fixed documents. Linear percentile tails are 0.025 divided by eight or four for the respective primary families. PCG64 seeds are 937218 and 937220. Other intervals are pointwise. The correct word’s rank is one plus the number of vocabulary scores strictly above its score. A positive log-rank saving means the correct word moved up on average in log space. Top-choice changes need not improve accuracy.

[Final adjusted comparisons](gate.csv) · [Loss, rank and control effects](effects.csv) · [Absolute NLL, perplexity and accuracy](absolute.csv) · [Pass four minus pass one](growth.csv) · [Trajectory means](trajectories.csv). In the trajectory table only the savings and gain columns have a loss-gap interpretation for gap rows. The remaining fields there are familiar minus excluded levels. The null direction is Fisher-orthogonal to the trained temperature move in the first experiment. The second uses a fixed random direction orthogonal in ordinary Euclidean coordinates. Neither is selected using outcomes.

## Measuring the local change

At each probe context let q be the original token probabilities. Subtract the q-weighted vocabulary mean separately from the original logit vector and from the logit tangent along the actual attention step. Call the resulting vectors z and x. Flatten the contexts and tokens into one index i. Let pᵢ be the context weight times its token probability. The predictive Fisher inner product is then

    ⟨x,z⟩ = Σᵢ pᵢ xᵢ zᵢ.

Centering discards a constant shift of all logits at a context, which softmax cannot detect. Use one scalar across contexts. For nonzero scaling energy, set α = ⟨x,z⟩ / ⟨z,z⟩. The residual x − αz is orthogonal to z, giving

    ‖x − a z‖² = ‖x − αz‖² + (a − α)² ‖z‖².

The second term vanishes only at a = α. Setting a = 0 splits total energy into residual and projected parts. If the scaling energy is zero, every scalar fits equally well. If the attention tangent itself has zero energy, a projected fraction is undefined.

## What the controls tell us

Write v for the uncentered original logits and d for the actual finite logit change. With 1 + α positive, scaling v by 1 + α preserves every order and tie. Dividing the edited logits by the same factor preserves every **edited** rank. Their displacement relative to baseline satisfies

    (v + d)/(1 + α) − v = (d − αv)/(1 + α).

The numerator uses the finite change. It can differ from the local projection residual. Any rank changes between baseline and edited logits survive this compensation in real arithmetic. A discrepancy between edited and compensated ranks should prompt checks of precision, ties and implementation. Identical ranks do not establish a pure confidence change.

For two tokens, the loss at correct-minus-incorrect margin m is log(1 + exp(−m)). Sharpening helps when m is positive and hurts when m is negative, keeping the ranking fixed in both cases. Consequently the size of a projected component alone cannot tell us the sign of the loss change. A rank change alone also cannot locate a cause inside the network.

## Formal scope

[Calibration.lean](Calibration.lean) checks the finite weighted algebra, strict order, ties, rank, compensation and binary loss example in exact real arithmetic. The choice of centering, predictive probabilities, differentiation and experimental estimates are empirical or mathematical inputs. The proofs make no guarantee about training behavior or new data. Run `sh proof.sh` in the local Lean 4.23.0 and Mathlib v4.23.0 environment. The [axiom audit](audit.log) covers all 18 statements with warnings treated as errors.

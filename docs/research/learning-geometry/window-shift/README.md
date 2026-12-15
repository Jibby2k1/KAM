# When the model does better after removing a learned correction

We trained a two-layer decoder with a learned piecewise linear correction to its queries. Then we switched off that correction in both layers, leaving the rest of the trained model untouched. We compared it with a matched decoder trained with ordinary dot attention from the beginning.

**All 16 paired starts gave the same tradeoff.** The model trained with the correction and evaluated without it had slightly lower loss on Europe PMC and Kubernetes and higher loss on Reuters and BillSum. We averaged the two orientations within each start. Training used Reuters and BillSum. All four evaluation samples had already been examined.

| Sample | Dot perplexity | Joint training, intact | Joint training, both off | Both off minus dot, millinats per token |
|---|---:|---:|---:|---:|
| Reuters | 38.696 | 38.649 | 38.792 | +2.457 [1.316, 3.689] |
| BillSum | 17.144 | 17.117 | 17.203 | +3.407 [1.849, 5.031] |
| Europe PMC | 255.297 | 255.199 | 254.680 | −2.418 [−4.088, −1.314] |
| Kubernetes | 410.729 | 410.880 | 409.193 | −3.747 [−5.211, −2.379] |

The external perplexity reductions are about 0.24% and 0.37%. These are small effects. The correction can affect what the rest of the model learns, even when it is switched off for prediction. This comparison does not isolate a particular learning mechanism. A new source could behave differently.

## Was it just a handful of passages?

The [previous experiment](../reciprocal/) used a second kind of model. It replayed the learned weights of the correction during training, with the extra gradient into the query blocked. For each passage, we averaged the loss change from borrowing or shuffling weights in one layer across layers, orientations and starts. This is the expected loss of choosing an edit uniformly. It is different from averaging the probabilities of several models.

![Share of helped passages and the effect of turning off both corrections](window-shift.png)

Switching helped 196 of 256 Europe PMC passages and 94 of 100 Kubernetes passages on average over those edits. Adjusted intervals for the fractions were 68.5–86.8% and 86.2–99.1%, conditional on the fits. The average loss changes stayed negative after dropping any one journal or Kubernetes group and after trimming 10% from each end. Removing the most improved passages first took 105 and 88 removals respectively to erase the mean benefit.

Disabling both corrections saved an additional 1.160 [0.565, 1.916] and 2.323 [1.686, 3.018] millinats relative to a random one-layer replacement on those external samples. It hurt more on both familiar samples. This extends the [earlier removal comparison](../gradient-coupling/) by asking how widespread the effect is and comparing directly with replacement. Removing both changes two layers and the total energy. It cannot tell us what disabling just the edited layer would do.

## Why a reliable preference can make routing less useful

Use eight starts to decide whether to switch each passage, then measure the saving on the other eight starts. Reverse the roles and average. The competitor applies the better uniform choice across the evaluation sample, chosen in hindsight. Both procedures see correct answers. This is a diagnostic of repeatability, unavailable to a live router.

![Range of passage-specific savings across balanced splits and decomposition into opportunity and mistakes](window-choice.png)

| Sample | Perfect passage choices | Cost of wrong choices | Mean saving | Splits positive in both directions |
|---|---:|---:|---:|---:|
| Reuters | 0.512 | 0.170 | +0.343 | 6,435 |
| BillSum | 0.563 | 0.194 | +0.369 | 6,435 |
| Europe PMC | 0.258 | 0.177 | +0.082 | 5,283 |
| Kubernetes | 0.046 | 0.108 | −0.063 | 0 |

These are millinats per token, rounded independently. The 6,435 ways to split the same 16 starts overlap. They measure sensitivity to the split and do not increase the number of independent fits. The first fixed split showed clear savings on Reuters and BillSum. Europe PMC was unresolved and Kubernetes lost ground. On Kubernetes every split had a negative two-direction average, even though the two halves agreed on 87% of choices on average.

### Worked example

Suppose replacement changes loss by −4, −2 and +1 on three passages. Always switching saves 5 in total. Perfect choices save 6. There is only 1 left to gain. A rule that correctly avoids the +1 but misses the −2 saves 4, losing 1 against always switching.

In general let b be the change in loss on the evaluation half and a the change on the deciding half. Switch if a is negative. Compared with perfect choices, the cost is zero when the decisions agree and |b| otherwise. If they disagree, zero lies between a and b, so the cost is at most |a−b|. Summing gives the exact accounting in the table. [Three Lean proofs](Decision.lean) · [Axiom audit](Decision.log). Lean 4.23.0 checked these statements with warnings as errors.

## Scope and checks

These exploratory analyses reuse the [same paired models and samples](../reciprocal/). There were 512 training updates, 2,457,600 next-token exposures per fit and 150 predictions per evaluation passage. The four samples contain 512 Reuters and 512 BillSum passages resampled individually, 256 Europe PMC passages in six journals, and 100 Kubernetes passages in 82 groups. Six journals limit precision. We checked archived hashes and reproduced ordinary dot, intact and removed predictions directly against the earlier training archive.

Each exploratory family used 100,000 paired bootstrap draws. Intervals have percentile tails 0.025 divided by the family size. Separate families do not provide a joint error guarantee over the research history. The passage analysis resampled groups conditional on the fixed fits and the fixed source-wide choices. Other comparisons resampled starts and groups independently and required agreement in at least 13 of 16 starts for a directional result.

- [Passage summaries](summary.csv) use 12 tests covering mean, fraction helped and savings for the first eight versus last eight starts in both directions. [All balanced splits](splits.csv) are descriptive. The permutation column in the summaries is expected saving after randomly reassigning passage choices.
- [Turning off both corrections](zero.csv) uses eight tests. [Midpoint diagnostic](mid.csv) compares each type of replacement with a coin flip between keeping both and disabling both, in a separate 12-test family. [Geometry](geometry.csv) gives centered correlations across disjoint halves for removal versus each edit. The covariance ratio in zero.csv uses all distinct pairs of starts and need not lie in [0,1].
- [Dot comparisons](dot.csv) use 16 tests. G is playback, G0 is playback with both corrections off, U is joint training, and switch averages the four replacement losses. [Ordinary removal](ordinary.csv) uses 12 tests comparing U0 with dot Z, U and G0. The table at the top reports U0 versus Z. Perplexity is exp(mean loss).
- [Check aggregate arithmetic](check.py) · [Draw the figures](chart.py). Scores use full precision before rounding. The aggregate files alone cannot regenerate resampled intervals.

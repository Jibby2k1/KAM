# The model can offset a correction without learning through its extra gradient

A correction changes both the prediction a model makes and the gradients used to train it. Which change makes the rest of the decoder move in the opposite direction?

**Replaying the correction’s weights was enough to recover the opposition on four text samples in both orientations.** We blocked the correction’s extra derivative into the query and excluded its weights from the optimizer and gradient clipping. The other weights still learned from the changed predictions. A separate model that learned its own correction with that derivative blocked did not beat dot attention on either external sample.

![How the two changes offset each other during ordinary training and detached replay](coupling.png)

## Read one panel

Train on Reuters and BillSum. Evaluate on Kubernetes. In the random orientation, take the replay with the extra derivative blocked and its readout frozen to a recording. Compare three predictions on each example.

| Change | Loss saved in millinats per target | Adjusted interval |
|---|---:|---:|
| Dot → replayed model, correction switched off at evaluation | +3.751 | +2.117 to +5.655 |
| Switch the correction back on | −4.060 | −5.677 to −2.406 |
| Net, by addition | −0.308 | Descriptive |

The sum uses unrounded values. The first change measures what happened to the rest of the model during training. The second measures the effect of applying the correction in that trained model. Both changes reversed direction on the familiar samples. Each passed the prespecified direction rule in all eight comparisons. The ordinary training result showed the same pattern.

The effects also opposed one another across passages. Under detached replay, we measured the first change on even starts and the second on odd starts, then reversed the halves. Within each sample, correlations across passages ranged from −0.91 to −0.37. Moving one series by one passage gave −0.04 to +0.11. These descriptive checks limit shared-run noise. A systematic effect of evaluating with the correction disabled can still contribute to both differences.

## What changed when we blocked the gradient?

![Switched-off evaluations and intact training comparisons](coupling-tests.png)

The extra gradient mattered in some comparisons. For example, on BillSum with random axes, blocking it under matched playback without readout clipping improved the switched-off model by 0.290 millinats per target, adjusted interval 0.055 to 0.548. Both BillSum orientations passed that direction test, while the other three samples did not. We cannot infer that gradients have no effect.

The global gradient norm triggered clipping on 222 of 8,192 updates pooled over starts in each condition and orientation. Including the readout in clipping under otherwise detached replay changed the mean switched-off loss by less than 0.00009 millinats per target in each comparison. Four differences passed the direction test, but the magnitude is negligible here.

For a model that must learn without a donor, ordinary training beat dot on all four familiar comparisons. Blocking the extra derivative while learning the readout also beat dot on those four, but lost to ordinary training in three of them. Neither approach established an advantage over dot on external text. We retain ordinary training as the reference.

## Does the layer matter?

Exchanging the two layers’ recordings weakened the difference between the switched-off model and dot. In an exploratory comparison with clipping held fixed, the mean difference moved toward zero in all 16 combinations of sample, orientation and backward rule. For example, on Kubernetes with random axes under blocked gradients, it fell from +3.752 to +0.987 millinats. The paired reduction was 2.764 [0.680, 5.307]. [Post hoc comparisons](placement.csv) use the same paired method with a separate family of 16 contrasts chosen after seeing the marginal effects.

The registered interaction did not establish that layer placement changes the effect of blocking the derivative. Exchanging both matrices changes their alignment, scale and contribution to the prediction at once. This experiment does not isolate an individual layer or establish a specialized circuit.

## How cancellation can arise without an extra gradient

Consider a learner with one prediction u and another with prediction v + w. Both use the same training example. The second learner updates v but receives w from a recording. Even with no derivative through w, it sees a different prediction error.

Write x = u − v for how far the second learner’s own output has moved back relative to the first. Let η be the step size. Suppose the two loss gradients differ by c times the prediction difference, as happens for half squared error with c = 1. The scalar gradient descent updates give

    x(next) = (1 − ηc)x + ηc w.

This follows by subtracting the updates and using (v+w) − u = w − x. If 0 ≤ ηc ≤ 1, the new offset lies between the previous offset and the current correction. From equal starts, a nonnegative, nondecreasing correction keeps the offset between zero and the correction. For a constant w and constant a = ηc, the remaining prediction difference after n steps is exactly (1−a)ⁿ w.

For example, fix w = 1 and a = 1/4. After eight steps, the rest of the learner offsets 0.900 of the unit correction, leaving a net change near 0.100. A loss increasing throughout this range prefers the switched-off prediction v to u, and u to v+w, allowing ties. With a decreasing loss the order reverses. This gives a mechanism for opposing effects with no feedback through the added branch. [Try the scalar model](https://www.raulv.dev/KAM/results.html#gradient-coupling)

[Six Lean statements](Tracking.lean) · [Axiom audit](Tracking.log). Lean 4.23.0 verified the recurrence, bounds, change in tracking error, induction, closed form and monotone loss implication. The scalar assumptions do not establish convergence of a transformer with AdamW. In particular, a changing readout can move in either direction.

## Which path did we cut?

In each of two decoder blocks, each pair of query coordinates q is replaced by q + W|Vq|. V stays fixed. At a given forward state, stopping the derivative through |Vq| preserves the scores, the direct path through q and the local derivative with respect to W. It also leaves the key and value computations live. Changes in the resulting attention or token error can still affect learning throughout the network.

We recorded both W matrices after every update of ordinary training and played the sequence back into separate fits. This fixes weights, not the numerical correction applied to a query. Once the models diverge their queries can change. A playback is a diagnostic with access to a donor run.

| Code | What happened during training |
|---|---|
| Z | Zero correction, matched against ordinary dot attention |
| U | Learned the full correction |
| H | Learned its own correction, blocking the additional derivative into q |
| T | Replayed U with the full backward computation as a reproducibility check |
| B | Replayed U and blocked the extra derivative into q |
| P, Q | Exchanged the two layers’ recorded readouts, with the usual derivative in P and blocked in Q |
| F, G | Replayed U, excluding the readout from the optimizer and clipping, with the usual derivative in F and blocked in G |

T, B, P and Q include readout gradients in global clipping before replacing their updated readout with the recorded value. F and G avoid this route entirely. In G, the rest of the model sees the effect of W on its forward computation but receives no additional query derivative through the absolute values. Z uses the same frozen-readout setup with zero values. A trailing 0 means the correction was switched off at scoring time. T duplicates U and contributes no independent starts.

## How we counted evidence

Sixteen paired seeds for each of two fixed perpendicular frames, random (O) and diagonal (P). Each two-block, 96-channel decoder trained on four passes over 4,096 windows from Reuters and BillSum. We scored the same previously examined 150-target windows after 8, 32, 128 and 512 updates. The 512-update comparisons used 100,000 paired bootstrap draws, resampling starts and groups independently. Reuters and BillSum each had 512 evaluation windows as units, Europe PMC had 256 windows in six journals and Kubernetes 100 windows in 82 groups. The very small journal count and extreme bootstrap percentiles limit precision.

Each of 144 comparisons required a two-sided 95% percentile interval adjusted by Bonferroni excluding zero and at least 13 starts agreeing. The broad mechanism rule required opposite effects in all eight sample and orientation combinations for G, matching the directions for U. Advancing H required beating both dot and U on both external samples in each orientation and ruling out losses above five millinats per target relative to dot on familiar samples. Earlier measurements and passage correlations are descriptive.

[Scores](means.csv) · [Contrasts](gates.csv) · [Clipping counts](clip.csv) · [Passage agreement](passage.csv) · [Plot code](chart.py). Positive A−B favors B. The interaction subtracts Q0−P0 from B0−U0. Passage correlations compare the change from dot to switched off on one half of starts with the change from switched off to intact on the other half. Parity selects the first half by even or odd start index. The shifted control moves the second series by one window. Shared training data and text difficulty still matter.

All 25 HPG L4 allocations completed in 1,368 allocated GPU seconds. The verification script initially omitted the four panel names. We supplied those names and rechecked the original files. Zero playback reproduced the archived dot control, and ordinary training and matched replay reproduced the [previous full correction](../query-onset/). The replay checked readout equality at every step. A separate calculation reproduced all 512 score rows and 144 prespecified contrasts. These are small decoders and previously examined sources.

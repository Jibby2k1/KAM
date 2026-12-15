# The correction partly reverses how the model scores alternative words

Two changes in next-token loss can cancel even when they move probability among entirely different words. We found a stronger pattern. **On the same passages, independently trained decoders made partly opposing changes across the vocabulary. The effect survived removing a confidence direction and the correct token.**

![Geometric view of opposition among alternative words](fisher-vectors.png)

Start at the left. Blue shows how the rest of a decoder trained with a correction differs from dot attention. Orange adds the correction from a different training start. Its leftward component partly undoes the first change. The dark arrow is the sum. Each triangle preserves the measured pooled inner products in its own two-vector plane, with lengths on a common scale. Diagram orientation is arbitrary. These are summaries across positions, not the trajectory of one token.

## How much survived the controls?

| Sample | Same model | Independent starts | Different passages | Matched minus different |
|---|---:|---:|---:|---:|
| Reuters | 76.1% | 29.5% | 14.7% | 14.8 pp |
| BillSum | 76.0% | 24.3% | 9.8% | 14.5 pp |
| Europe PMC | 54.2% | 17.3% | 5.3% | 12.0 pp |
| Kubernetes | 50.7% | 11.5% | 4.6% | 6.8 pp |

These are percentages of combined squared displacement canceled at update 512 in detached replay, after removing scale and the correct token. They average the two orientations, with differences taken before rounding. They are **not improvements in perplexity or accuracy**. Using one model for both changes shares a middle prediction, so the first column alone overstates the evidence for a pattern shared across starts. The drop can also reflect real variation between models.

The independent-start result passed the adjusted positive-direction rule in all eight replay comparisons. For example, Kubernetes with random directions canceled 11.54% [5.88%, 18.06%]. All eight pairs agreed in that cell. Matching passages exceeded the shifted comparison in every cell. Cancellation remained positive even after shifting, so part of the pattern persisted across passages. Ordinary joint training produced similar estimates, from 11.24% to 29.45%. We did not test equivalence between training rules.

![Matched and shifted cancellation by training rule and control](fisher-offset.png)

## When did this pattern appear?

At update 32, the difference between matched and shifted passages was under one percentage point in absolute value on every replay sample, averaging the orientations. At 512 it ranged from 6.8 to 14.8 points. In an exploratory breakdown, the gap grew in eight of eight pairs on BillSum and Europe PMC and seven of eight on Reuters and Kubernetes. We measured two checkpoints. They do not establish the exact timing of the change. [Descriptive comparison](specificity.csv)

![Same fit, different fit and reference checks at two training stages](fisher-reference.png)

With equal weights across the vocabulary, the late independent-start effect ranged from 7.1% to 22.4% in replay. Weighting more probable words more heavily made the effect larger in each cell. Using the two dot models’ mean reference scores also preserved the direction. Across 96 pooled same-fit checks, half the unprojected local Fisher squared displacement differed from the exact KL by at most 1.72% relative to KL. This approximation check does not convert projected or cross-fit effects into measured KL.

The defensible claim is about a recurring pattern of output changes in small decoders. We have no evidence here that a decoder deliberately corrects itself, that the opposing changes are a defect, or that suppressing them would improve prediction. The familiar sources showed stronger opposition **and** small net benefits in the earlier training comparison.

## From token loss to the whole vocabulary

Suppose a model increases the score of “river” and decreases that of “road”. A second change reverses the first one on “river”. The next-token loss for “river” can return close to its starting point even if “road” is still suppressed and “forest” has taken its place. We need to inspect all the scores. [Try a five-word example](https://www.raulv.dev/KAM/results.html#fisher-offset).

We start from the [matched playback study](../gradient-coupling/). Write Z for the dot model’s logits, O for the logits of a separately trained model with its correction switched off at evaluation, and I for the same model with the correction intact. All are vectors of 2,046 scores before softmax at the same prefix.

- x = O − Z measures the difference in the rest of the trained model.
- y = I − O measures what restoring the correction adds.
- A same-fit comparison uses the same O twice. The primary comparison pairs x from one training start with y from a different start, then exchanges their roles. This removes the shared fitted middle term. The sum in this comparison is a hypothetical change, not the prediction of a single trained model.

For the primary comparison, a third dot model with an independent initialization and order supplies a reference distribution p. All fits share the training corpus, tokenizer and architecture family. A lexical direction that repeats across starts can be a property of the data or training setup.

## A measure of opposition

Adding the same constant to every score leaves all probabilities unchanged. Center each change by subtracting its p-weighted mean. For centered changes use the categorical Fisher inner product

    ⟨x,y⟩ = Σᵢ pᵢ xᵢ yᵢ.

Pool squared lengths and inner products over tokens, windows, both pairing directions and seed pairs before dividing. Define the cancellation fraction

    C = 1 − ‖x+y‖² / (‖x‖² + ‖y‖²)
      = −2⟨x,y⟩ / (‖x‖² + ‖y‖²).

Equal opposite changes yield 100%. Orthogonal changes yield zero. Equal parallel changes yield −100%. If y = −x/2 the directions are exactly opposite, but C is 80% because their sizes differ. A zero denominator is assigned zero. This statistic measures squared displacement in score space, not a percentage of next-token loss saved.

## Removing two possible explanations

A change proportional to the reference logits can sharpen or flatten the distribution. For each prefix we remove the best weighted fit to a constant and the reference logits. This is one common scale direction. It does not remove every possible calibration effect. Next we include an indicator for the observed token, after projecting that indicator off the other two directions. No outcome enters training or any deployed predictor through this diagnostic.

To see why this leaves just the alternatives, let rᵢ = xᵢ − a − b zᵢ for candidate i, where z denotes the reference scores. Giving the correct token t a free coefficient c makes the weighted error

    Σ(i ≠ t) pᵢ rᵢ² + pₜ (rₜ − c)².

For any a and b the optimal c is rₜ when pₜ is positive. The remaining fit is therefore a weighted regression on the alternatives alone, retaining their original weights. Because the reference differs from the two compared fits, this removes a coordinate of score space. The actual probability of the correct token can still change through normalization.

[Projection and opposition identities](FisherOffset.lean) · [Axioms](FisherOffset.log) · [Correct-token elimination](Alternatives.lean) · [Axioms](Alternatives.log). Lean 4.23.0 checked seven finite-sum results with warnings treated as errors. The proofs cover the algebra conditional on these inputs. We compared numerical projections against direct weighted least squares, including 240 checks deleting the target explicitly.

## Measurement and uncertainty

U is ordinary joint training. G trains the decoder with a recorded sequence of correction weights. G blocks the extra derivative from the correction to the query and excludes the readout from gradient clipping. G still sees the forward effect of the correction and needs a donor. O and P in the axis column denote random perpendicular and diagonal features. Each condition uses eight independent pairs formed from 16 starts. Orientations share the same starts. We compare updates 32 and 512 after training on Reuters and BillSum. At 512 each fit has seen 2,457,600 next-token targets over four passes.

All samples were previously examined. Reuters and BillSum have 512 evaluation windows each. Europe PMC has 256 windows in six journals. Kubernetes has 100 in 82 groups. Each window contributes 150 targets. We independently resampled pairs and data groups, using individual windows as groups on familiar text, in 100,000 paired bootstrap draws per panel. The 48 endpoint tests used two-sided 95% percentile intervals with Bonferroni adjustment and at least seven of eight pair estimates agreeing. Eight pairs, six journals and extreme quantiles limit interval precision.

A broad claim required all eight replay cells to pass at the specified removal level. The wrong-passage control rolls the second change by one window within each evaluation batch, keeping the token position and the first passage’s reference. We required the matched point estimate to exceed that control in every cell for a passage-specific pattern. This is descriptive. The shuffle changes norms, can retain related passages and does not supply an independent significance test. Other controls use the two dot models’ mean logits or equal weights. The equal-weight comparison uses the third dot model’s scale direction.

[All tests](gates.csv) · [Lengths, inner products, cosines and cancellation](geometry.csv) · [KL check](kl.csv) · [Plot code](chart.py). In the geometry table, same and cross use third-model weights. Local uses each start’s own dot model. Pair uses the mean-logit reference. Both removes the scale and target. Exact KL compares dot with a displacement applied at dot. For y this is hypothetical. Half the local squared length approximates KL for small changes.

All 16 HPG L4 allocations completed, totaling 2,374 allocated GPU seconds. The replays matched archived training losses, optimizer and parameter hashes, and prediction scores. The independent checker initially compared unprojected KL against projected lengths. After correcting that lookup it reproduced 576 geometry summaries, 96 KL rows and 48 bootstrap tests without changing the primary analysis. [Check the published tables](verify.py).

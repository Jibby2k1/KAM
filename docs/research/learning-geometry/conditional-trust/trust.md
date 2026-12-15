# Knowing when to trust a neural estimate

The learned gate distinguished situations where a neural prediction deserved a higher weight. It often placed that weight too low. Only scikit-image cleared the full test against an equal blend. Keep the equal blend as a baseline.

![Learned and retrospectively optimal trust](trust.png)

For the figure, sort eligible test decisions by the predicted neural weight separately in each project and start. In each fifth, find the single weight minimizing retrospective log loss. Average over starts. This diagnostic uses answers only for the green line. It is not an attainable oracle. [Bins](bins.csv).

## What transfers?

We use the [conditional model](README.md) described in the training comparison. Each input has a 150-token causal prediction window. A new eligible piece is an ID absent from its prefix and made of at least two ASCII letters after stripping whitespace. The online order-two Witten–Bell model and frequency prior fix all other probabilities and the total mass of this group. The gate only splits this mass across the candidate IDs by mixing the neural and smoothed bigram conditional distributions.

Both experts remain frozen. The bigram uses 96 prior files and the previously selected 53.1081 pseudocount. For each of three decoder starts, train on 10,825 eligible events from pandas, NetworkX and NumPy. Inputs are eligible prior successor count, distinct successors, their probability mass, both entropies, and Jensen–Shannon divergence. The latter is the entropy of the equal mixture minus the mean component entropy. It measures how informative observing a draw from that mixture would be about which predictor generated it. It need not tell us which predictor is right.

|Test|Targets|Affected|Equal PPL|Combined PPL|Combined top one|Savings vs equal, millinats/token|
|---|---:|---:|---:|---:|---:|---:|
|Bokeh|18,750|5,509|115.35|115.04|28.88%|2.65 [−1.84, 8.84]|
|scikit-image|21,450|6,373|125.45|124.25|25.57%|9.59 [5.96, 14.41]|
|Vim help|18,900|6,165|213.25|213.23|22.07%|0.09 [−3.49, 3.02]|

The combined gate saved 1.85, 3.81 and 1.57 millinats over the coverage-only gate. All adjusted lower limits were positive. Two means missed the prespecified two-millinat threshold. Only the comparison against neural backoff passed on all three. Backoff treats neural probabilities as the base of a smoothed bigram and learns the pseudocount. Here this coverage-dependent rule was substantially worse than a simple constant. [All scores](scores.csv) · [Tests](tests.csv).

Intervals resample top-level subpackages (16 and 19) or two-letter Vim filename prefixes (47) and three decoder starts, 50,000 paired draws, Bonferroni correction over 15 comparisons. The tests condition on training files. Vim group names are imperfect dependence proxies. One window per file, no exact shared 32-ID run with the enumerated banks. No broad language claim.

## Why can disagreement fail?

Given true-token probabilities q and g, write the neural weight as (1+t)/2 and let a=(q−g)/(q+g). The mixture probability divided by its equal-blend value is 1+ta. Two examples with opposite edges a and −a given the same unequal weight have product ratio 1−t²a², below one for nonzero ta. This worsens their total log loss. [Lean](Gate.lean) verifies the ratio and product algebra with [standard axioms](proof.log). Differentiating log(1+ta) at zero motivates the diagnostic linear rule from a quadratic expansion. Its perplexities were 115.05, 124.30 and 213.19, close to the fitted nonlinear rule.

Relative to a fitted source constant, write u for the fractional probability change. Log gain = u − (u−log(1+u)). The first term splits into a mean weight shift and an alignment term measuring covariance with the loss gradient. On Vim, alignment of 21.28 millinats per affected decision was offset by a 21.70 curvature cost. A positive mean shift of 7.81 remained. [Attribution](attribution.csv). These units differ from full-token savings.

## Follow-up checks on opened panels

- Refitting the gate intercept on other groups in each test project yielded savings of 4.28, 10.90 and 0.72 over equal. Allowing the slope to change too yielded 4.28, 10.98 and 2.01. The same groups recur across calibration fits. These means describe sensitivity. [Offsets](offsets.csv).
- Add the three information features to coverage in every order, retraining each subset. Average marginal contributions from neural entropy were 1.39, 2.67 and 1.42 millinats per total token. Bigram entropy contributed 0.03, 0.23 and −0.15. Divergence contributed 0.44, 0.92 and 0.31. These model-specific refits are not causal effect estimates. [Parts](parts.csv).
- Holding coverage inputs fixed, entropy beat the top-two gap and collision entropy on every panel. The interval vs maximum probability included zero on Vim. The matched identity controls permuted the bigram probabilities while preserving each entropy. Substituting the altered divergence in a frozen model hurt. After retraining with that feature, only scikit-image clearly favored authentic alignment over both controls. [Specificity](alignment.csv).

No direct KAM or pretraining advantage follows from a learned output gate.

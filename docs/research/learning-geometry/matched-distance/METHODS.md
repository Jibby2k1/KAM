# Matched-distance procedure

Use the [encoding probe study](../policy-exchange/README.md) models and directions fitted on FineWeb-Edu, with the same nine assignment and initialization combinations. Score each physical prefix in both encodings. Require an earlier change of tokenization, a common suffix start, the same last four input IDs, and a valid next token. The next token need not be identical. The test populations are C4, arXiv and PubMed. These were previously examined panels. Scores are averages over positions in the paired subset, not all-token perplexities.

At a selected position let h denote the input to the second block. Change only the input used to make the query. Keep the keys, values and skip connection fixed. With u the unit direction of the encoding probe and h′ the paired state in the other view, define d = ⟨h′ − h, u⟩. Compare displacements du, −du and dv for four fixed mutually orthogonal unit vectors v perpendicular to u. The sign and size of d come from the two states, never from the prediction target. We use a separate basis and displacement for each trained model.

## Matching

For each of 24 paths (two models × two views × six directions) compute KL from the original output to the endpoint. Within the fit and prefix choose the smallest of those divergences or 0.0005 nats, whichever is smaller. This ensures that each continuous path reaches the target at some interpolation coefficient in [0,1]. Run 17 bisection steps on each hidden-state segment, retaining a bracket with endpoints on opposite sides of the specified divergence. The procedure does not establish monotonicity or uniqueness. Apply the intervention before query normalization and recompute the logits at each step. We do not interpolate the logits.

Use complete pairs with target ≥ 10⁻⁷ nats and deviations ≤ 1% of target in every path. Endpoints remain available without filtering. The separate derivative calculation uses forward-mode automatic differentiation through the original query and excludes only pairs where any directional standard deviation is ≤ 10⁻¹⁰. Both procedures operate without the label for the selected position. Matching on prediction movement does not match the Euclidean size of the internal perturbation.

## Estimation

Within each source and fit, sum eligible token losses over both views with equal weights. Subtract the mean of the four controls from the swap. Average the nine within-fit contrasts equally. Paired bootstrap intervals resample 768 groups of four windows per source 12,000 times with PCG64 seed 9415, in the order C4, arXiv, PubMed. Within each resample recompute each fit's denominator. Intervals condition on the fitted models. They do not cover future seeds or generalization to new sources.

The planned stronger radial claim requires ≥90% coverage in every fit, positive lower 95% nominal limits for both radial's excess and its difference from dot, positive differences in every seed average and every assignment average, and a positive mean derivative contrast, on all three sources. Failure of any requirement rules out promotion. A positive result on these opened panels alone would still need independent confirmation.

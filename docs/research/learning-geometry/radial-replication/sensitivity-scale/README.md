# A larger erasure effect can hide a weaker response per unit

In six early CPU fits, supervision increased the KL effect of fully erasing the marker coordinate to 1.49–1.82× baseline. At the same physical distances along the whitening-defined axes, it produced only 0.51–0.54× the baseline response. The supervised states had farther to move. This compares output sensitivity, with no claim about accuracy.

![Dependence on the metric and the physical size of a move](scale.png)

This qualifies our [earlier measurement of the shortcut](../coordinate-paths/README.md). We saw a large effect in a geometry that measures distances relative to the variability of trained states. The direction, physical length and reference distribution all matter. Holding the actual displacement fixed and expressing it in different coordinates preserves the response.

[Interactive example](https://www.raulv.dev/KAM/results.html#sensitivity-scale) · [Worked example and nine Lean results](proof/README.md) · [Finite interventions](finite.csv) · [Spectra](spectrum.csv)

## A direct distance check

We used the same dot and radial decoders, each with a baseline, explicit input marker and training-only marker supervision. One shared start at 128 updates. The same 64 XSum and 64 arXiv positions per fit were used throughout. KL is measured from the original model distribution to its edited distribution, without consulting the observed next token. Each range covers the four decoder and source combinations. The numerator is training-only supervision and the denominator is baseline.

| Rule for selecting a direction | Fixed distance, KL ratio | Full erasure, KL ratio | Erasure distance ratio |
|---|---:|---:|---:|
| Raw reader normal | 0.546–0.574 | 2.41–3.04 | 2.14–2.25 |
| Covariance times reader normal | 0.515–0.537 | 1.49–1.82 | 1.79–1.89 |

The fixed-distance comparison averages both signs at each of 0.1, 0.5, 1 and 2 Euclidean units. The table ranges include all four distances. Full erasure moves each recipient far enough to set the centered reader output to zero. Its distance is the root mean squared movement across recipients. The two tests also differ in sign and how the movement varies with the input, so the distance ratio alone cannot quantitatively predict finite KL.

## Why the local ordering reverses

For an axis selected by a reader with coefficients w, a unit move in whitened coordinates corresponds to a physical displacement proportional to Cw, where C is the shrunk training covariance. In raw coordinates we would move along w itself. Normalize w to length one and C to trace 192. Write G for the average Fisher matrix in raw coordinates, with eigenvalues corresponding to the local sensitivity of different directions. The sensitivity relative to the average over all directions in dimension d is

    R(M) = d wᵀMGMw / [(wᵀMw) tr(GM)].

At M = I, supervision gives 2.53–2.60× the average versus 4.35–4.51× for baseline. At M = C, it gives 22.22–23.71× versus 11.99–12.28×. These reference averages include the reader direction. The earlier shortcut analysis used its perpendicular complement. The [trace check](decomposition.py) reproduces the earlier ratios under that convention.

Interpolate M = (1−t)I + tC with each model's own training covariance. The supervised and baseline curves crossed once per panel at t between 0.067 and 0.072, obtained numerically from the rational functions. This interpolation is a diagnostic. It was introduced after observing the reversal. It supplies no preferred t. A [separate two-dimensional proof](proof/README.md) shows that a shared change of metric alone can also reverse an ordering.

## Which factor did the work?

[Three factors](factors.csv) · [Direction and concentration](decomposition.csv). Split the ratio into sensitivity per unit along the rotated direction, squared physical length, and the change in average reference. Under trace normalization the ratio of squared step lengths for supervision versus baseline was 3.52–3.62. Direction and reference contributions to the log change both went the other way. The squared length term therefore more than accounts for the local reversal in this factorization. Rescaling C cancels in R, so individual factors must be interpreted with this normalization stated.

Within whitened geometry, a second identity separates concentration and alignment. Divide the sum of per-site largest eigenvalues by the sum of traces. Multiply by the reader's summed response divided by the sum of largest eigenvalues, then by 192. In this comparison the first fraction changed relatively little and the second rose substantially. It would be misleading to describe this as alignment independent of geometry. The raw-coordinate comparison reverses the latter change.

## Checks and scope

We reconstructed 768 local Jacobians and matched the archived automatic derivatives along the reader. We tested a fixed physical displacement in both coordinate systems and required agreement of both endpoint ratios and the three-factor identity. The finite check reproduces the earlier whitened erasures and unedited outputs. The raw and whitened relative sensitivities use the same states. These are exploratory diagnostics on opened articles. Larger effects do not imply that representing the marker improves predictions.

[Initial design](PLAN.md) · [Metric follow-up](SCALE.md) · [Finite check](FINITE.md) · [Calculation](compute.py) · [Jacobian](jac.py). Individual training states are excluded from this release. Regenerate the figure with `python3 chart.py` from the aggregate curves and finite measurements.

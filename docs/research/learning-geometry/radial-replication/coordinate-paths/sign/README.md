# The sign convention matters for a finite control

A spectral routine can return either sign of an eigenvector. In this construction the two control edits are paired with opposite signs, which might appear to remove the ambiguity. There is another choice inside the interpolation. Reversing just one endpoint changes the line along which the controls move. The [finite algebra](proof/README.md) describes when that happens.

We re-created all six early CPU fits and repeated the original measurement on the same 768 recipient states. Changing the relative sign preserved the **mean local sensitivity** of the pair at all sites. At full distance it changed eligibility for 15 of the 754 exact local matches. The original orientation qualified 585, the alternative 582, and 576 qualified under both. On those 576 shared measurements, the sign of the per-recipient loss contrast changed twice. The largest absolute change among the 12 common-set mean contrasts was 3.62 millinats per target. The same point can remain eligible and have a different effect.

Averaging all four finite edits before applying the KL criterion qualified 583 measurements. This removes sign dependence for the particular two eigenvector lines. Repeated eigenvalues can introduce a separate basis choice. The two-by-two controls do not resolve every such ambiguity. Use the full four edits for a sign-invariant estimate and show sensitivity to the eligible set.

## How to read the tables

- [Membership and outcome changes](effects.csv). The first and other columns count eligible measurements for each interpolation. The two mean contrasts use only common recipients. The four-effect column uses its own four-way eligibility rule. Do not subtract those means to infer a treatment effect.
- [Observed and model-expected gap](centered.csv). All quantities are millinats per target. A positive loss difference means the erasure was more costly than the controls. KL is the expectation of that contrast under the unedited model. Subtracting it gives a centered residual, as shown by the [finite identity](center/README.md). The shift is the second orientation minus the first, averaged over the specified subset. The four rule uses both orientations equally.
- [Design](PLAN.md) · [Computation](check.py) · [Eligibility](mask.py). Selection uses no target losses. We compared against the original archived KLs, verified all six training traces, and checked the Jacobian against a separate chain-rule calculation. The maximum absolute discrepancy in a Jacobian entry was below 1e−12.

The recipient sets are small and dependent. One start, two article sources, an early checkpoint and one position do not support a generalization claim. For example, the radial supervised model on arXiv gave a mean centered gap of −30.54 millinats with a median of −0.99. Removing one observation could shift its mean above zero. The sign check is a test of the intervention procedure.

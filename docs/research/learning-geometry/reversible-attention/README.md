# Two ways to change attention

[Try the sliders](https://www.raulv.dev/KAM/results.html#reversible-attention)

![Three points before, during and after a shear](../../../demo/reversible-query.png)

[PairQuery](PairQuery.lean) verifies that adding a residual with Lipschitz constant L below one preserves distances up to factors 1−L and 1+L. In particular, different inputs stay distinct. A concrete reversible shear produces three decisions unavailable to a single affine score difference on this line. The example uses keys (0,1) and (0,0), so the score gap equals the height. Invertibility concerns the query map alone. The later score projection can discard information.

[RowEntropy](RowEntropy.lean) verifies the normalized entropy identity and its derivative for arbitrary finite nonempty score rows. For pᵢ proportional to exp(t zᵢ), H′(t) = −t Varₚ(z). This is strictly negative for positive t if at least two scores differ. Multiplication by a positive scalar preserves all pairwise inequalities on the same row. A sharp distribution says nothing on its own about the usefulness of the values read.

These are exact real-arithmetic results. The sliders use floating point and illustrate a constructed example. Neither result establishes a benefit in trained models.

## Recheck

With Lean and Mathlib v4.23.0 in a Mathlib project, run the following for each file.

```sh
lake env lean -DwarningAsError=true PairQuery.lean
lake env lean -DwarningAsError=true RowEntropy.lean
```

The files print all theorem dependencies. Compare the logs for [the five geometry results](PairQuery.log) and [the six entropy results](RowEntropy.log). Each lists only propext, Classical.choice and Quot.sound.

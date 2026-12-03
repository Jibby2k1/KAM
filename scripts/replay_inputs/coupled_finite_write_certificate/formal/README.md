# Shared-query finite exclusion in Lean

For fixed keys, values and positive stock masses, a write that lies within a specified Euclidean error of a target must reach a threshold along any chosen witness direction. Exact normalization converts this condition to a nonnegative signed exponential sum. A common score shift multiplies the sum by a positive factor and preserves its sign.

Two bounds keep the correlations induced by one shared query. The secant bound centers at the weighted mean of the negative rows. The exponential tangent then puts their weighted sum above their total mass. Each positive row receives a certified affine bound over its score interval. All linear terms combine into a single inner product. Its maximum on the query ball is bounded by the radius times the norm of the combined coefficient. The Taylor bound uses the same shared inner product for both signs. Its positive terms retain a remainder bounded by the remainder at the positive endpoint of the symmetric interval.

The two final certificates apply throughout a finite query ball. They accept outward row widths and affine or Taylor bounds as hypotheses, so the source of these enclosures can vary. They also accept an outward budget for the error in the witness direction. The real-arithmetic proof neither executes nor certifies a floating-point kernel or the mechanism proposing a witness. A nonnegative upper leaves the target unresolved.

## Exact cancellation example

Four score rows have directions \((-1,-1,1,1)\) and signed coefficients \((1,-11/10,1,-11/10)\). For coefficient radius \(r=\log(5/4)\), the negative weighted mean is zero and the two secant slopes cancel. The bound is
\[
e^r+e^{-r}-11/5=-3/20 .
\]
The independent box referenced to zero gives \(37/50\). Either reference at a score row gives \(1517/2000\). Thus the exact shared-query bound certifies negativity, and all three independent shifts remain inconclusive. This is a separate exact fixture for the signed numerator calculation.

## Replay

Use Lean 4.23.0 commit `50aaf682e9b74ab92880292a25c68baa1cc81c87`, built Mathlib v4.23.0 commit `37df177aaa770670452312393d4e84aaad56e7b6`, and Python 3.9 or newer.

```sh
./check.sh /path/to/mathlib /path/to/lean /path/to/python3
```

Replay checks the source manifest, validates the Mathlib pin, rebuilds with warnings as errors, and audits all 19 named public theorems. The audit permits the standard Mathlib axioms `propext`, `Classical.choice`, and `Quot.sound`.

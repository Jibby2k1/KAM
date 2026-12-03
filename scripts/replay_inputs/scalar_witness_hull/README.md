# Which write gaps can a linear witness detect?

Let \(A\) be the nonempty set of writes at a fixed coefficient budget and \(t\) the target. Write \(C=\overline{\operatorname{conv}} A\). In any complete real inner-product space, the best uniform linear witness gap is
\[
\max_{\|u\|\le1}\inf_{w\in A}\langle u,t-w\rangle
    = \operatorname{dist}(t,C).
\]
The left side is a maximized guaranteed gap, so the result does not require a compact write set or attainment of the inner infimum.

For any proposed direction, a uniform lower bound persists on \(C\) because it defines a closed half-space. Cauchy–Schwarz gives the upper bound by \(\operatorname{dist}(t,C)\). If the distance is positive, the residual to the closest point of \(C\), divided by its norm, attains the bound. The Hilbert projection inequality proves this for every write. The zero witness attains the bound for a target in \(C\).

A uniform linear certificate can separate a target by a tolerance only when the target is farther than that tolerance from the closed convex hull. More accurate exponential brackets and a better direction can reveal a separation from this hull. A hole inside the hull requires other information even if the single-direction bound is exact. The guarantee concerns Euclidean norms in the applicable finite chart and does not diagnose any particular experimental nonmatch.

## Antipodal write example

The antipodal write constraint \(2s-1+b^2\ge0\) implies \(s^2+b^2\ge1/4\). Consequently the original two-dimensional write has distance at least \(1/2\) from \((0,0)\) in Euclidean coordinates as well as in the previously measured sum of absolute coordinates. The uniform write \((1/2,0)\) attains the Euclidean bound. The missing midpoint is in the convex hull of the two individually exposed payload limits, so its best uniform linear gap is zero.

## Replay

Use Lean 4.23.0 commit `50aaf682e9b74ab92880292a25c68baa1cc81c87`, built Mathlib v4.23.0 commit `37df177aaa770670452312393d4e84aaad56e7b6`, and Python 3.9 or newer.

```sh
./check.sh /path/to/mathlib /path/to/lean /path/to/python3
```

Replay checks the source manifest, validates the Mathlib pin, rebuilds with warnings as errors, and audits all six named public theorems.

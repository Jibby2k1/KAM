# What the early-minus-late gap can detect

Within a single start, layer, scorer and metric, subtract the three-head mean for each condition. Keep each physical head in its original slot. For one coordinate write the four readings as follows.

| Prefix order | Suffix 0 | Suffix 1 |
|---|---:|---:|
| 0 | a | b |
| 1 | c | d |

For report outcomes this table exists separately for each paired report. For the remote attention probe the table contains fixed development measurements. See [the design](../STATS.md) and [estimator](../infer.py).

## The common interaction cancels

The early edges are c−a and d−b. Their mean is E. The late edges are b−a and d−c. Their mean is L. Both pairs have the same half-difference I=(d−c−b+a)/2. Thus their average squares are

$$
\frac{(E-I)^2+(E+I)^2}{2}=E^2+I^2,\qquad
\frac{(L-I)^2+(L+I)^2}{2}=L^2+I^2.
$$

Subtracting yields (E−L)(E+L)=(c−b)(d−a). Summing over three heads and dividing by three gives the dot product of the two diagonals divided by three. The secondary alignment with an early coordinate h is hE=h[(c−b)+(d−a)]/2. The implementation sums these alignment terms over heads without dividing by three.

**A zero gap can mask strong dependence on order.** Take a=d=1 and b=c=−1. Both average squared edges equal four, while both mean edges and the gap vanish. To realize centered triples use the displayed coordinate, its negative and a zero coordinate. Both three-head energies are then 8/3. This is exact algebra for equally weighted matched edges. It requires no assumption that the optimizer responds additively to order.

## Removing self-pairs for report outcomes

For n greater than one and two scalar report arrays, define

$$
 B(x,y)=\frac{(\sum_i x_i)(\sum_j y_j)-\sum_i x_i y_i}{n(n-1)}
 =\frac{\sum_i\sum_{j\ne i}x_i y_j}{n(n-1)}.
$$

The same-edge estimate B(x,x) equals (n times the squared sample mean minus the sample mean of squares) divided by n−1. With two reports and values +1 and −1, the sample mean is zero but B(x,x)=−1. Keep the sign. A negative estimate is possible even when the underlying squared mean is nonnegative.

Treat a,b,c,d now as report arrays. In each edge energy replace an ordinary square by B(x,x). The shared interaction term becomes B(I,I) and cancels as before. Lean verifies the resulting gap exactly as B(c−b,d−a), including the ordered sum with j different from i. The code sums the three coordinates and divides by three. Its two-dimensional projection uses the [centered dot-product identity](../../head-orders/xpieceorderplane-v1/proof/README.md).

Under independent identically distributed reports conditional on the fitted models, distinct reports give the product of population means in expectation. In a bootstrap sample the excluded diagonal refers to identical draw slots. Different slots can carry the same report identity. Independent uniform draws therefore average over all original index pairs, giving the product of empirical means as shown by `all_pairs`. Adding the original off-diagonal gap minus the original plug-in gap restores the conditional location. This correction does not apply to the fixed development probe.

## Verification and scope

[Edges.lean](Edges.lean) checks the real scalar identities, the two examples and the finite sums. Averaging coordinates preserves the identities by linearity. Statistical assumptions, bootstrap coverage, software execution, finite precision, causal mechanisms and actual training outcomes remain outside the proof. In particular the contrast compares two time periods of different lengths and cannot identify a better permutation or per-update leverage.

Run `sh proof.sh` with Lean and Mathlib 4.23.0 available. [audit.log](audit.log) contains 12 theorem checks with warnings treated as errors. All use only propext, Classical.choice and Quot.sound.

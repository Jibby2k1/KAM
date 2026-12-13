# When a shuffle changes the gap

Imagine an early shuffle that increases dot loss by one millinat and decreases radial loss by one. The gap moves by two. A later shuffle increases both losses by two. Both models move farther, yet their gap stays put. The theorem `example_reversal` verifies this example on any nonempty finite collection of pairs.

## Two perpendicular directions

Let $x_i$ and $y_i$ be the signed changes in dot and radial score from their respective controls in paired cell $i$. Each cell gives a point in a plane. Movement along the diagonal changes both scores together. Movement perpendicular to it changes the gap. The orthogonal projections are $(c_i,c_i)$ and $(d_i,-d_i)$, where

$$
c_i = (x_i+y_i)/2,\qquad d_i = (x_i-y_i)/2.
$$

Write $M(x)$ for the mean of $x_i^2$ across cells, $A(x,y)$ for the mean of $x_i y_i$, and $R(x)=\sqrt{M(x)}$. These are uncentered quantities. The total squared motion splits exactly.

$$
M(x)+M(y)=2M(c)+2M(d).
$$

For dot minus radial, the change in the gap is $x_i-y_i$. Its mean squared displacement is

$$
S = M(x-y) = 4 M(d) = M(x)+M(y)-2 A(x,y).
$$

A common shift can vary arbitrarily across cells and still leave $S$ unchanged. The cancellation term $-2 A(x,y)$ becomes positive when the signed changes tend to oppose each other in this product-weighted sense. The RMS bounds follow from Cauchy–Schwarz.

$$
|R(x)-R(y)| \le \sqrt{S} \le R(x)+R(y).
$$

The squared mean shift and the variation around that shift both count toward sensitivity. For $g=x-y$,

$$
S = \bar g^2 + M(g-\bar g).
$$

Thus a large RMS displacement can coexist with a zero average change. Its size alone cannot establish an improvement.

## What makes early sensitivity larger?

For early changes $(x,y)$ and late changes $(u,v)$, the mean difference of squared gap displacements is $S_E-S_L$. The theorem `early_iff` gives the exact test for a positive contrast.

$$
S_E>S_L \iff
2\big(A(u,v)-A(x,y)\big) >
\big(M(u)-M(x)\big)+\big(M(v)-M(y)\big).
$$

If each model moves less in RMS early, both terms on the right are positive. The late changes must align more strongly by enough to overcome that difference in total motion. The example at the top has left side of the inequality $10$ and right side $6$, so the contrast is $4$ squared millinats.

## Scope and verification

[Shuffle.lean](Shuffle.lean) uses finite paired real-valued scores and equal cell weights. The same algebra applies to loss or log rank, analyzed separately. It does not establish empirical sensitivity, statistical significance, the mechanism of training or a privileged learning period. Run `lake env lean -DwarningAsError=true Shuffle.lean` with Lean and Mathlib 4.23.0. The [axiom audit](audit.log) records only propext, Classical.choice and Quot.sound for all 21 theorems.

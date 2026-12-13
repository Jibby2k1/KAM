# Which directions must disappear to equalize source means?

Work in the centered, whitened hidden coordinates. Let $\mu_i$ denote each fit source’s mean and $P$ a linear projection satisfying $P^2=P$. Keep the remainder $R x=x-Px$. Averaging commutes with $R$, so each transformed mean is $R\mu_i$. Applying $P$ to the remainder gives zero. Adding back the original $Px$ restores $x$ exactly.

## A minimal subspace

For each pair of sources,

$$
R\mu_i=R\mu_j \iff P(\mu_i-\mu_j)=\mu_i-\mu_j.
$$

A projection fixes exactly the vectors in its range. Hence all means coincide after removal precisely when the range contains the span of the mean differences. Even a general linear subtraction that equalizes the means must remove a space containing these differences.

Why can the experiment use the centered means directly? The fit fractions satisfy $\sum_j w_j=1$ and $\sum_j w_j\mu_j=0$. Then $\mu_i=\sum_j w_j(\mu_i-\mu_j)$, so both spans coincide. Projecting onto this span removes the smallest possible subspace by inclusion. With four sources, the centering relation leaves at most three independent directions. The observed rank requires a numerical check.

## What survives

Any shared affine function of the remaining hidden coordinates has the same mean output on the fit sources. This includes an affine logit after mapping back. The two untouched features can still separate sources. Differences in spread, nonlinear probabilities and held-source behavior also remain possible.

[Centroid.lean](Centroid.lean) proves the weighted-sum, projection, restoration, affine and span statements in real arithmetic. The [Lean audit](centroid.log) covers eight statements with warnings treated as errors. Floating-point accuracy and predictive effects are empirical checks.

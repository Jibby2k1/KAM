# When does a head really subtract the current token?

A negative gate always reduces the current token’s weight if there are earlier keys with positive mass. Actual subtraction depends on how much weight the token had to begin with. At a gate of −0.25, an initial weight of 40% falls to 25%, while an initial weight of 10% falls to −12.5%.

## Derivation for one query and head

Hold the values and the original attention probabilities fixed. Write $x$ for the current value, $w$ for its attention probability and $y$ for the weighted mean of the earlier values after renormalizing their weights. With only one key, take any $y$ because its coefficient is zero. The local output is $h=wx+(1-w)y$. A scalar $c=\tanh(s)$ moves the head along the line through the two means.

$$
h_{\rm signed}=h+c(x-h)=p x+(1-p)y,\qquad p=w+c(1-w).
$$

Since $1-p=(1-c)(1-w)$, the earlier mass stays nonnegative. When $c<1$ the precise condition for subtraction is

$$
p<0 \quad\Longleftrightarrow\quad w<\frac{-c}{1-c}.
$$

At $c=-0.25$ the threshold is 20%. At equality the current value drops out. A single-key row always returns $x$.

## What the clamp removes

Set $p_+=\max(0,p)$ and use $h_{\rm bounded}=p_+x+(1-p_+)y$. This leaves all nonnegative rows unchanged. A row that crossed the threshold now returns $y$. The displacement is exact in any real normed vector space.

$$
h_{\rm bounded}-h_{\rm signed}=\max(0,-p)(x-y),\qquad
\|h_{\rm bounded}-h_{\rm signed}\|=\max(0,-p)\,\|x-y\|.
$$

A negative weight changes the output under clamping precisely when the two values differ. For example, a weight of −12.5% and a distance of 4 give a displacement of 0.5. This motivates measuring both the frequency of subtraction and the displacement it produces.

Among all replacements with nonnegative current weights that retain the earlier conditional proportions, clamping moves the output as little as possible. Geometrically it takes an extrapolation beyond $y$ back to the nearest endpoint of the segment from $y$ to $x$. Other ways to redistribute weight among earlier tokens may have different geometry.

## Why test a logit bias?

A finite bias on the current logit multiplies its odds by a positive factor $r$. Its new probability is $rw/(rw+1-w)$, strictly positive for $0<w<1$. If $p<0$ and $x\ne y$, this biased output is strictly farther from the signed output than the clamp is. A learned bias can approach the boundary arbitrarily closely as $r$ approaches zero.

These are fixed-row results before output projection. Subsequent layers can cancel a displacement. Retraining can change the values and weights. The results give no ordering of language-model losses.

## Verification

[Subtract.lean](Subtract.lean) proves 14 theorems including the threshold, direction, norm, nearest replacement and separation from positive odds scaling. The proof starts with the two-value decomposition and takes the bias odds formula as the definition of the comparator. It covers real arithmetic, with no assumptions about a particular training algorithm.

With Lean 4.23.0 and Mathlib v4.23.0, run `lake env lean -DwarningAsError=true Subtract.lean`. The [axiom audit](audit.log) lists only `propext`, `Classical.choice` and `Quot.sound` for every theorem.

# How far can distant content move an attention head?

A head can put 90% of its weight on earlier text and still give exactly the same output as its recent keys alone. This happens when the two groups have the same weighted mean value. The size and direction of the difference between those means matter.

## One attention row

Fix a query. Split its unmasked keys into disjoint near and distant sets. Let the attention weights be nonnegative and sum to one. Write $p$ for their sum on distant keys, $x$ for the near weighted mean and $y$ for the distant weighted mean. Each group uses its own weights divided by its mass. Assign a zero vector to a group with zero mass. Summing the two groups gives

$$
h=(1-p)x+p y=x+p(y-x).
$$

This is an exact vector identity for either dot or radial attention. If $p=1$, the near mean is only a convention. It cannot represent a fresh softmax over the near keys in that case.

## A controlled intervention

Hold the weights fixed. Replace each distant value vector with the same vector $z$, such as a matched donor mean. The output moves by

$$
h_{\rm patched}-h=p(z-y),\qquad
\left\|h_{\rm patched}-h\right\|=p\|z-y\|.
$$

For instance, take $x=(2,0)$, $y=(2,4)$ and $p=1/4$. The head returns $(2,1)$. Replacing the distant mean with the near mean moves it by $(0,-1)$. Replacing it with its own mean moves it by zero. Both the original-mean replacement and a zero-mass patch are exact controls. A fixed linear output projection $F$ transmits the change as $p(Fz-Fy)$. A change in the kernel of that projection vanishes.

## Why changing the text is a different experiment

A prefix swap can change the near mean, distant mean and mass simultaneously. If the new quantities are $u,z,q$, one exact accounting is

$$
h'-h=(1-p)(u-x)+p(z-y)+(q-p)(z-u).
$$

Here the means change first and the mass changes last. A different order redistributes interaction terms. A prefix swap alone cannot isolate a fixed-weight value effect. Even an unchanged suffix can acquire different hidden states from preceding layers. None of these identities predicts the sign of a downstream loss change.

## Verification

[AttentionSplit.lean](AttentionSplit.lean) proves the finite-sum decomposition, mass bounds, fixed-weight replacement effect and norm, controls, joint change, pure mass effect and linear projection identity for real vector spaces with a norm. These statements assume exact arithmetic. They do not verify model code, GPU roundoff, semantic evidence use or improvements through learning.

Run `lake env lean -DwarningAsError=true AttentionSplit.lean` with Lean 4.23.0 and Mathlib v4.23.0. The [audit](audit.log) covers all 12 theorems. The only axioms reported were `propext`, `Classical.choice` and `Quot.sound`.

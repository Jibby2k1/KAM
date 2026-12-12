# When two learning signals point in the same direction

[Lean proof](CreditGeometry.lean) · [Compiler and axiom audit](CreditGeometry.audit) · [Exact examples](CREDIT_FIXTURE.json) · [Calculation](credit_fixture.py) · [Figure code](credit_plot.py)

Predicting whether a token is in memory and predicting which token it is put two demands on the same network. At the output, the demands meet at a right angle in the geometry of the predicted probabilities. Farther back, the same parameter may help one task while hurting the other. An observed angle gives a quantitative lower bound on how much that shared map must stretch some directions relative to others.

![A pair of normalized output gradients is orthogonal in Fisher geometry. A constructed linear map takes the unit circle to an ellipse and narrows the angle to 53.1 degrees. The curve gives the minimum squared stretch ratio.](credit-geometry.png)

For trained gradients, see the [six-arm decoder comparison](NATIVE_CREDIT.md). The graph uses a constructed three-token law. It illustrates an exact bound. Measuring distortion in a trained network requires actual gradients and a specified output distribution.

## One observed token suffices

Fix a prefix and a positive categorical forecast $p$ on a finite vocabulary. Let $C$ be the class containing the observed token $y$. On a memory hit use the remembered set. On a miss use its complement. Keep the class assignment fixed when perturbing logits. Set $m=\sum_{i\in C}p_i$ and $q_i=\mathbf 1_{i\in C}p_i/m$. Then

$$
-\log p_y = -\log m - \log q_y.
$$

The negative log likelihood splits into an event loss and a conditional token loss. Add $t$ to logit $j$. For any nonempty set $A$, the corresponding log partition is $\log\sum_{i\in A}p_i\exp(t\,\mathbf 1_{i=j})$. At $t=0$ its derivative equals the probability of $j$ conditional on $A$. Taking the differences between the vocabulary, the class, and the singleton $\{y\}$ gives the logit gradients

$$
e=p-q,\qquad c=q-\delta_y.
$$

Both sum to zero. For centered logit gradients $u,v$ the categorical Fisher cometric is $\langle u,v\rangle_* = \sum_i u_i v_i/p_i$. Indeed the logit Fisher $F=\operatorname{diag}(p)-pp^\mathsf T$ sends the vector with entries $u_i/p_i$ back to $u$. One can add a constant to this solution without changing its pairing with $v$.

Because $c$ is zero outside $C$ and sums to zero inside it, and $e_i/p_i$ is constant inside $C$, we have

$$
\langle e,c\rangle_* = 0,\qquad
\|e\|_*^2 = 1/m-1,\qquad
\|c\|_*^2 = 1/p_y-1/m.
$$

These are pointwise identities, including cases where one component vanishes. Reweighting the two losses by $r,s$ gives exact squared norm $r^2(1/m-1)+s^2(1/p_y-1/m)$. At unit weights it is $1/p_y-1$. Holding $p_y<1$ fixed, the fraction assigned to the event is $p_y(1-m)/(m(1-p_y))$. It rises from zero to one as class mass decreases from one to $p_y$.

For example take $p=(3/8,1/8,1/2)$, $C=\{1,2\}$, and $y=2$. We obtain $e=(-3/8,-1/8,1/2)$ and $c=(3/4,-3/4,0)$. Their squared Fisher lengths are 1 and 6. Their ordinary Euclidean dot product is $-3/16$. The metric matters even before propagating the gradients into parameters.

## What a measured cosine certifies

Assume both components are nonzero. Use $e/\|e\|_*$ and $c/\|c\|_*$ as orthonormal input axes for a fixed linear map $T$. For example $T$ could be the transposed Jacobian of the logits with respect to the parameters. Denote the two images by $u,v$, write $a=\|u\|^2$, $b=\|v\|^2$, $d=\langle u,v\rangle$, and let $\rho=d/\sqrt{ab}$. Suppose a positive lower bound $L$ and upper bound $U$ hold for every squared stretch on this plane, so for all real $x,y$,

$$
L(x^2+y^2) \le a x^2 + 2dxy + b y^2 \le U(x^2+y^2).
$$

The two test rays $(1/\sqrt a,\pm1/\sqrt b)$ have the same input length. Their squared output lengths are $2(1+\rho)$ and $2(1-\rho)$. Taking the larger divided by the smaller gives the sharp bound

$$
\frac U L \ge \frac{1+|\rho|}{1-|\rho|}.
$$

This ratio concerns **squared** lengths. The corresponding bound on the singular-value ratio uses the square root. The figure maps the two input axes to $(2,1)/\sqrt 5$ and $(2,-1)/\sqrt 5$. The cosine is $3/5$. The two squared stretches along the diagonals are $8/5$ and $2/5$, so their ratio attains the lower bound of four. Changing the sign of one image flips cooperation to conflict while preserving the ratio. Orthogonality alone gives no upper bound, since a map may stretch one axis far more than the other while preserving a right angle.

## Connecting the theorem to measurements

- Use the same forecast $p$, class, and logit parameters for both derivatives. A discontinuous change of selected tokens or an extra gradient route through a second model would require a new derivation.
- For a batch, treat each position as a distinct output in a direct sum with its own Fisher cometric. The two stacked gradients are orthogonal by adding their zero pairings. Summing the per-position parameter contributions is part of the linear map. A bound from a batch cosine concerns the batch plane. It cannot identify which token produced a conflict.
- A positive, common preconditioner $P$ can be incorporated by using $T=P^{1/2}J^\mathsf T$, giving the cosine for the inner product $g^\mathsf T P h$. Separate adaptive optimizer states, clipping and finite Adam steps need independent checks. A negative cosine alone does not prove worse held-out predictions.
- A class equal to the vocabulary gives zero event derivative. A singleton class gives zero token derivative. When either mapped vector vanishes, its cosine is undefined. Collinear nonzero images rule out a positive lower stretch on the plane.

## Reproduction

The [20 checked statements](CreditGeometry.audit) include the coordinate derivatives, centering, Fisher inverse action, exact split, energies, scalar Gram inequality and sharp witness. Connecting that inequality to a specific network requires the common-map assumptions above. In a Lean 4.23.0 project with Mathlib v4.23.0 run `lake env lean -DwarningAsError=true CreditGeometry.lean`. Use `python3 credit_fixture.py` to verify the identities with exact fractions for every positive four-token law with denominator seven, all classes and all targets in each class. This gives 640 cases and 5,120 finite-difference derivative comparisons. Use `python3 credit_plot.py` with NumPy and Matplotlib to render the example.

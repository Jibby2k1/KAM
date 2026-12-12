# How much can a new cue help a gate?

A new feature can improve a forecast for two different reasons. It may carry evidence about the next word. It may also give an underfit gate an easier way to express a forecast it could already have made. On a fixed mixture segment we can bound the second contribution by checking only two directions.

[Interactive example](https://www.raulv.dev/KAM/cue-bound.html) · [Film](https://www.raulv.dev/KAM/cue-bound.html#film) · [Lean proof](CueBound.lean) · [Compiler and axiom audit](CueBound.audit)

## The result at one coarse observation

Fix $X=x$. Let $D$ be a cue and $Y$ the next word. Both alphabets are finite. Write $u_{dy}=P(D=d,Y=y\mid X=x)$, with marginals $w_d$ and $p_y$. Drop marginal symbols of zero mass. Joint cells may have zero mass. Define $b_{dy}=w_dp_y$ and use natural logarithms, counting a zero-mass term as zero.

Let $L,U$ be two strictly positive word distributions shared across all cue values at this $x$. Every allowed forecast has the form $Q_a=(1-a)L+aU$, with $0\le a\le1$. The coarse forecast is $q=Q_{a_0}$ and the richer rule can choose **any** $f_d=Q_{s(d)}$. A copy law with zeros can be used inside such a segment by keeping the maximum copy share below one and taking the resulting positive forecast as the upper endpoint.

For any alternative $r$, define its directional improvement at $q$ by

$$
A_q(r)=\sum_y p_y\frac{r_y}{q_y}-1,
\qquad
\delta=\max\{A_q(L),A_q(U)\}.
$$

The expected log-score gain obeys

$$
\underbrace{\sum_{d,y}u_{dy}\log\frac{f_d(y)}{q_y}}_{G_x}
\;\le\;
\underbrace{\sum_{d,y}u_{dy}\log\frac{u_{dy}}{b_{dy}}}_{I_x}
+\log(1+\delta)
\;\le\; I_x+\delta.
$$

Here $I_x$ is the mutual information of the conditional law at this one observation. The endpoint term is nonnegative. It vanishes **if and only if** $q$ maximizes the true expected log score on the whole segment. At such a comparator a cue can improve expected log score by at most $I_x$. A poor use of the cue can still hurt prediction.

## Why two endpoint checks suffice

**1. Separate true association from forecast error.** Set $R_{dy}=f_d(y)/q_y$ and $Z=\sum_{d,y}b_{dy}R_{dy}$. The finite change-of-measure inequality gives $G_x\le I_x+\log Z$. To see this, define the probability law $v_{dy}=b_{dy}R_{dy}/Z$. Expanding the divergence gives

$$
D_{\mathrm{KL}}(u\Vert v)=I_x-G_x+\log Z\ge0.
$$

The formal proof uses the tangent inequality $\log t\le t-1$ cell by cell. It proves the same bound with any positive upper bound on $Z$ in place of $Z$ itself. The independence law $b$ is a comparison distribution. The true law $u$ can have arbitrary dependence.

**2. Control the cross moment.** The directional function is affine in the alternative word law. For each $d$,

$$
A_q(f_d)=(1-s(d))A_q(L)+s(d)A_q(U)\le\delta.
$$

Weighting by $w_d$ yields $Z=1+\sum_d w_d A_q(f_d)\le 1+\delta$. Feasibility of $q$ gives $0=A_q(q)\le\delta$. This proves the logarithmic price. The simpler linear price also follows directly by summing the unscaled tangent inequality.

**3. Identify when the price disappears.** Write $S(r)=\sum_y p_y\log r_y$. Direct differentiation gives

$$
\left.\frac{d}{dt}S((1-t)q+t r)\right|_{t=0}
=\sum_y p_y\frac{r_y-q_y}{q_y}=A_q(r).
$$

For any two points on the segment the whole connecting path is feasible. At a maximum the positive-step difference quotients at zero are nonpositive, so their limit is nonpositive too. This argument includes endpoint optima. Conversely, $S(r)-S(q)\le A_q(r)$ by the logarithm tangent bound. If the two endpoint directions are nonpositive, every feasible direction is nonpositive, and $q$ is optimal.

## A useful failure case

Suppose the cue is independent of a fair binary outcome. Use endpoints with success probabilities $0.18$ and $0.82$. A coarse forecast of $0.30$ can be improved to $0.50$ for **both** cue values. The gain is $\tfrac12\log(25/21)\approx0.0872$ nats while $I_x=0$. Here $\delta=52/105\approx0.4952$ and $\log(1+\delta)\approx0.4023$. The bound correctly allows this improvement. It need not be tight. The larger score alone cannot identify the information carried by the cue.

## Scope and verification

* The change-of-measure inequality, expected-log-score derivatives and first-order optimality condition are classical. The contribution here is a checked specialization that makes the two endpoint tests and the comparator assumption explicit for a memory gate.
* A common segment requires its two endpoint laws to be fixed conditional on $X=x$. If the decoder or copy law changes with the cue within a cell, retain the general $Z$ term unless a separate common-family argument is available. If $X$ already determines $D$, then $I_x=0$. Finite feature maps can still benefit from a change of representation.
* For a finite distribution of coarse observations, multiply each bound by $P(X=x)$ and sum to obtain $I(Y;D\mid X)+\mathbb E_X\log(1+\delta_X)$. This last averaging step is outside the Lean file. The information is under the true joint outcome law. The model's information about a latent copy choice is a separate quantity.
* The endpoint derivatives use the true outcome marginal. A fitted, regularized or calibrated comparator need not maximize population log score. Plugging sample estimates into the formula yields a diagnostic that needs its own uncertainty analysis. The inequality alone establishes no empirical improvement.
* Lean 4.23.0 checks 21 statements including `price`, `gain_endpoints`, `directional`, `optimal_sign`, `zero_iff_best`, `gain_optimal` and `gain_log_endpoints`. The stronger and simpler bounds are proved separately. With Mathlib v4.23.0 on the Lean path, run `lean -DwarningAsError=true CueBound.lean`. The audit lists only `propext`, `Classical.choice` and `Quot.sound`.

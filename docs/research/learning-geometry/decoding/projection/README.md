# What could a better readout fix?

Freeze a feature map and fit the best linear logit on a fixed table. The loss it recovers measures a **readout gap**. The excess it leaves measures a **limitation of this feature map with this readout class**. A nonlinear reader could use the same features differently. The split holds under the weights and targets used to establish optimality.

## Two rows, two sources of error

Give two contexts equal weight. Their true event probabilities are ¼ and ¾. A constant reader predicts ¾ for both. Its optimal replacement predicts ½. Adding a separate indicator for each context permits exact predictions.

| Reader | Forecasts | Mean log loss in nats | Excess over truth |
|---|---|---:|---:|
| Current constant | ¾, ¾ | 0.83699 | 0.27465 |
| Best constant | ½, ½ | 0.69315 | 0.13081 |
| Two indicators | ¼, ¾ | 0.56234 | 0 |

Refitting recovers $\log 2-\tfrac12\log 3$ nats. Expanding the basis recovers $\tfrac34\log 3-\log 2$ more. The [exact example](Example.lean) verifies both terms.

**Change only the weights** to ⅙ and ⅚. The former optimum now loses to the ¾ reader. Their loss difference, current minus former optimum, is $\log 2-\tfrac23\log 3<0$. Both contexts still have positive weight. The [shift proof](Shift.lean) verifies the reversal.

## Derivation

On a finite table take nonnegative weights $w_i$, targets $t_i\in[0,1]$ and frozen features $\phi_i$. A constant feature permits an intercept. Set $z_i(a)=a^\top\phi_i$, $p_i(a)=\sigma(z_i(a))$ and $A(z)=\log(1+e^z)$. Use sums throughout. Normalize weights to one for means.

$$L(a)=\sum_i w_i[A(z_i(a))-t_i z_i(a)],\qquad
g(a)=\sum_i w_i[p_i(a)-t_i]\phi_i.$$

Write $D(q\Vert p)$ for the weighted sum of Bernoulli KL divergences, and $H(t)$ for the summed target entropies with the same weights. Logs are natural. Terms with zero target mass contribute zero.

Subtract the losses for two readers. Add and subtract the same difference with targets replaced by $p(a)$. The replacement gives KL and the leftover is the score paired with the coefficient change.

$$L(b)-L(a)=D(p(a)\Vert p(b))+(b-a)^\top g(a).$$

The score is the gradient because $A'=\sigma$. A finite unconstrained optimum has zero derivative along each coordinate. Conversely the identity and nonnegative KL make every zero-score point globally optimal. For such an $a$,

$$L(b)-H(t)=\underbrace{D(t\Vert p(a))}_{\text{best achievable excess}}+
\underbrace{D(p(a)\Vert p(b))}_{\text{readout gap}}.$$

The first term is zero exactly when some finite readout matches the targets on all positive-weight rows. The second is zero exactly when both logits agree there. Redundant features can leave coefficients nonunique.

If a wider class contains every original logit vector and has optimum $p_+$, the first term further splits as $D(t\Vert p_+)+D(p_+\Vert p(a))$. This identifies the achievable gain from that specific expansion.

## Checks before interpretation

- An approximate fit leaves an explicit remainder, at most $\varepsilon\|b-a\|_1$ in magnitude when every score coordinate is at most $\varepsilon$ in absolute value. A small score alone gives no uniform guarantee for unrestricted competitors.
- Compute the remainder on the table being analyzed. A regularized optimum, a constrained fit or a shift in weights can leave nonzero unpenalized scores.
- Existence matters. One positive label and a free intercept already give a case with no finite optimum. With hard labels, zero target entropy is an empirical reference. Calling it population uncertainty requires a separate argument.
- For squared loss with a linear prediction, residual orthogonality yields the analogous exact split into optimum squared error and squared prediction displacement.

## Verify locally

With Lean 4.23.0 and matching Mathlib on the Lean search path, run `bash proof.sh`. The [audit](audit.log) checks 47 declarations with warnings treated as errors. [Bernoulli](Bernoulli.lean) covers probabilities and KL. [Features](Features.lean) gives the general potential identity and squared-loss case. [Projection](Projection.lean), [Optimum](Optimum.lean) and [Nested](Nested.lean) give the readout theorems.

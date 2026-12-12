# When can we reuse a fitted gate?

A gate decides how much probability to take from memory. If we change a feature's units, we can rewrite a fitted gate to give exactly the same predictions. If the new feature also carries an error, the two predictors' agreement on the observed token determines how much that error can cost.

[Lean proof](CueTransport.lean) · [Axiom audit](CueTransport.audit)

## Change units and keep the function

Take a finite set of cues $x_j$. The fitted score before clipping is

$$
f=u+\sum_j w_j\frac{x_j-m_j}{s_j}.
$$

The new system reads $x'_j=k_j x_j+b_j+e_j$ and standardizes it as $(x'_j-n_j)/d_j$. Assume $k_j,s_j,d_j>0$. Here $e_j$ measures the part of the change the affine map misses. Transfer the weights **and the intercept** using

$$
w'_j=\frac{w_jd_j}{k_js_j},\qquad
u'=u+\sum_j\frac{w_j(n_j-b_j-k_jm_j)}{k_js_j}.
$$

Substitution cancels the centers and gives the exact signed error

$$
f'-f=R=\sum_j\frac{w_j e_j}{k_js_j}.
$$

When every $e_j=0$, both systems agree on every input. For a common final logit rule $t=o+a\,\mathrm{clip}(f,-h,h)$ with $h\ge 0$, clipping cannot increase distances, so $|t'-t|\le |a|\,|R|$.

## How much can one token's score move?

Fix the native and memory probabilities $p,c\ge 0$ of the observed token, with $p+c>0$. A sigmoid gate assigns memory share $\sigma(t)=e^t/(1+e^t)$. At any finite logit, the mixture probability and log score are

$$
q(t)=\frac{p+ce^t}{1+e^t},\qquad \ell(t)=\log q(t).
$$

Set $v=e^t$. Differentiating and completing a square gives

$$
\ell'(t)=\frac{(c-p)v}{(p+cv)(1+v)},\qquad
(p+cv)(1+v)-v(\sqrt p+\sqrt c)^2=(\sqrt p-v\sqrt c)^2\ge 0.
$$

The mean value theorem then bounds any finite switch.

$$
|\ell(t')-\ell(t)|\le
\underbrace{\frac{|\sqrt c-\sqrt p|}{\sqrt c+\sqrt p}}_{\kappa(p,c)}
\,|t'-t|\le |t'-t|.
$$

The multiplier is zero when the predictors agree and one when exactly one probability is zero. For positive $p,c$, the derivative magnitude attains $\kappa$ at $t=\log(\sqrt p/\sqrt c)$. This gives the best uniform derivative bound across all logits. A particular finite switch can cost less.

For nonnegative row weights $\alpha_i$, the absolute change in total weighted log score is at most $\sum_i\alpha_i\kappa_i|t'_i-t_i|$ by the triangle inequality. Weights summing to one give the same bound on mean log loss in nats.

## A one-feature check

Suppose $f=-0.4+0.8(x-10)/2$ and $x=14$. Change units to $x'=3x+2=44$ and standardize around $35$ with scale $4$. The converted intercept is zero and the weight is $8/15$. Both scores equal $1.2$.

Now add $0.75$ to the new reading. The score rises by $0.10$. With cap $8$, strength $0.5$ and offset $-0.6$, the deployed logit moves from $0$ to $0.05$. For $p=0.04$ and $c=0.16$, the mixture probability rises from $0.10$ to about $0.10150$. The change is **0.01489 nats**, below the agreement bound $0.05/3\approx 0.01667$ nats.

## Scope

This is a deterministic calculation for a fixed fit in real arithmetic. The exact conversion requires a coordinatewise affine change in the features actually supplied to the gate. Nonlinear feature changes can leave a residual. The score bound holds with fixed component predictions. Refitting with regularization, changing either predictor, and transfer to a new population require separate checks.

Lean 4.23.0 with Mathlib v4.23.0 checked all 20 theorems with warnings treated as errors. The audit lists only the standard axioms.

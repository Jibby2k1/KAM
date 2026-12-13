# What ordinary loss protects in a count mixture

A [pure mixture objective](../../../mixture-training/population/README.md) can reward a neural predictor that gives zero probability to a real outcome. Giving ordinary neural log loss half the objective prevents that at the population optimum. There is also a quantitative guarantee.

**At the ideal optimum, every neural probability lies between one half and four thirds of the true probability. Standalone regret is at most $1/28$ nat per target.** This bound is uniform over finite vocabulary sizes and fixed count distributions. It compares two ideal predictors at one prefix. It does not limit how badly a particular training run can perform.

## Setup and solution

Let $q$ be the true distribution, $c$ the fixed count distribution and $p$ the neural predictor, free to choose any probability vector. The deployed mixture is $m=(p+c)/2$. Use natural logarithms and minimize

$$
J(p)=\tfrac12 H(q,p)+\tfrac12 H(q,m),
\qquad H(q,p)=-\sum_{i:q_i>0} q_i\log p_i.
$$

A positive-mass target missing from $p$ gives infinite loss, even when the count model covers it. Lean uses `WithTop ℝ` for this case. A target of zero true mass contributes zero.

There is one normalizing scale $t\in[1/2,2/3]$ such that the following probabilities sum to one. They form the unique minimizer.

$$
\boxed{p_i^*=tq_i-\frac{c_i}{2}
+\sqrt{(tq_i)^2+\left(\frac{c_i}{2}\right)^2}.}
$$

For positive $q_i$, the optimum raises the neural probability above truth exactly when

$$
(1-t)c_i < (2t-1)q_i.
$$

Reversing the inequality lowers it. The cutoff is shared across the vocabulary and depends on both distributions through $t$.

## Why this solution works

**One coordinate.** On the positive support, a common marginal benefit per unit of probability requires

$$
t q_i\left(\frac1{p_i}+\frac1{p_i+c_i}\right)=1.
$$

Solving the quadratic gives the displayed root. Equivalently $p_i=t q_i(1+p_i/(p_i+c_i))$. The same responsibility factor appears in the training gradient. The proof works with the polynomial identity, avoiding division at a coordinate where both probabilities vanish.

**Normalization.** Write $f(x,b)=x-b/2+\sqrt{x^2+b^2/4}$. For $x,b\ge0$,

$$
x\le f(x,b)\le2x,\qquad f(x,b)\ge(9x-b)/5.
$$

The last inequality follows by projecting $(x,b/2)$ onto the unit vector $(4/5,3/5)$. Thus the sum at $t=1/2$ is at most one, and the sum at $t=2/3$ is at least one. The sum is continuous and increases by at least the increase in $t$. This proves existence and uniqueness, and the first pair of bounds gives $q_i/2\le p_i^*\le4q_i/3$. The support of $p^*$ is exactly that of $q$.

**Strict optimality.** For a competitor $z$ covering all true outcomes, apply $\log u\le u-1$ to both probability ratios. On positive targets,

$$
tq_i\left(\log\frac{z_i}{p_i^*}+\log\frac{z_i+c_i}{p_i^*+c_i}\right)
\le tq_i(z_i-p_i^*)\left(\frac1{p_i^*}+\frac1{p_i^*+c_i}\right)=z_i-p_i^*.
$$

The inequality is strict on changed coordinates. For zero true mass, compare zero with $z_i$ directly. Summing gives $2t[J(p^*)-J(z)]\le0$, strictly for any different competitor. When $p^*\ne q$, strict optimality also implies that the deployed gain over using $p=q$ strictly exceeds the positive standalone penalty.

## A sharper bound on average damage

The probability floor alone gives a $\log 2$ bound. The normalization and the shared count distribution give a considerably smaller bound. Below, abbreviate $p=p^*$, put $m_0=2t-1$ and define $u_i=2tq_i-p_i$. Then $\sum_i u_i=m_0$. The root equation implies $c_i(p_i-u_i)=2p_i u_i$. It follows that

$$
\frac{u_i^2}{p_i}\le(1-4m_0)u_i+2m_0^2 c_i.
$$

For $p_i,c_i>0$ the slack is exactly $2(m_0c_i-u_i)^2/c_i$. If $c_i=0$, then $u_i=0$. Zero-support coordinates contribute zero to the left. Expanding $2t(q_i-p_i)=u_i-m_0p_i$, squaring, dividing by $p_i$ and summing gives

$$
\chi^2(q\Vert p)=\sum_{i:p_i>0}\frac{(q_i-p_i)^2}{p_i}
\le\frac{m_0-3m_0^2}{(1+m_0)^2}\le\frac1{16}.
$$

The final inequality is equivalent to $(1-7m_0)^2\ge0$. The constant **$1/16$ is attained** by the binary example below.

For $r=q_i/p_i\ge3/4$, the scalar log bound is

$$
r\log r-r+1\le\frac47(r-1)^2.
$$

On $3/4\le r\le1$, use $\log r\le 2(r-1)/(r+1)$. For $r\ge1$, use $2\log r\le r-1/r$. Lean checks both via monotone functions with nonnegative derivatives. Multiply by $p_i$ and sum. The linear terms cancel, leaving

$$
H(q,p^*)-H(q,q)=D_{\mathrm{KL}}(q\Vert p^*)\le\frac47\chi^2(q\Vert p^*)\le\frac1{28}.
$$

This gives a standalone perplexity ratio of at most $e^{1/28}\approx1.03636$. The KL bound is a certificate, with no claim of sharpness.

## An example attaining the chi-square bound

Take $q=(0.3,0.7)$ and $c=(1,0)$. The normalizer is $4/7$ and $p^*=(0.2,0.8)$. The mixture moves from $(0.65,0.35)$ to $(0.60,0.40)$. Its loss improves by about 0.06946 nats per target while the standalone loss worsens by about 0.02817. The formal example checks the optimum and chi-square equality. The loss changes are rounded illustrations.

## What to check in practice

This is a fixed-distribution result. The count model used for training can differ from a full-data count model at deployment. Temperature calibration can also change both components. Shared neural parameters, finite data and incomplete optimization can prevent attainment of the per-prefix solution. The probability floor and regret bound make no promise for these cases. A lower bound on the per-target gradient coefficient alone cannot prove a lower bound on fitted probabilities.

## Verification

[Anchor.lean](Anchor.lean) contains the formal statements. Start with `exists_scale`, `unique_scale`, `strict_optimum`, `unique_optimum`, `guarantees`, `chi_attained`, `tradeoff` and `movement`. Run `sh proof.sh` with Lean 4.23.0 and matching Mathlib on the Lean path. The [axiom audit](audit.log) lists 27 theorems checked with warnings treated as errors. Only `propext`, `Classical.choice` and `Quot.sound` appear.

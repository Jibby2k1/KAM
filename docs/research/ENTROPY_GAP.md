# What does the entropy gap measure?

[Lean proof](EntropyGap.lean) · [Compiler and axiom audit](EntropyGap.audit)

[Interactive probability triangle](https://www.raulv.dev/KAM/entropy.html) · [Test on a new publisher](MEMBERSHIP_CONFIRM.md)

Consider a native reader that gives two remembered tokens equal probability. A learned reader changes those odds to 80/20. Reversing them to 20/80 preserves the entropy gap, total variation distance and KL divergence from the native reader. If the true frequencies are 80/20, the first change saves **0.193 nats** per prediction and the second costs **0.639 nats**. The same sign reversal holds for arbitrarily small nonzero tilts from 50/50.

## Two contributions to concentration

Let $p$ and $q$ be native and learned token probabilities conditional on membership in the same memory set. Assume a finite nonempty set, both distributions strictly positive and normalized, and natural logarithms. With $H(p)=-\sum_i p_i\log p_i$,

$$
\Delta=H(p)-H(q)=D(q\Vert p)+\underbrace{\sum_i(q_i-p_i)\log p_i}_{T}.
$$

The first term measures departure from the native forecast. The signed term $T$ measures movement toward tokens that the native reader already favored. It can also equal the negative of that divergence, leaving the entropy unchanged. Writing $\mathrm{TV}(p,q)=\tfrac12\sum_i|p_i-q_i|$,

$$
|\Delta-D(q\Vert p)|\le \mathrm{TV}(p,q)\log\frac{\max_i p_i}{\min_i p_i}.
$$

Subtracting the midpoint of the native log probabilities leaves $T$ unchanged because probability changes sum to zero. The remaining weights are bounded by half the log range. Every binary pair attains equality. A uniform native forecast makes $T=0$, yet the opening example shows why the predictive sign still requires evidence about outcomes.

Along $p_t=p+t(q-p)$, the derivative at zero of $H(p)-H(p_t)$ is $T$. Whenever $p_t$ stays positive the exact remainder obeys

$$
0\le H(p)-H(p_t)-tT = D(p_t\Vert p)
\le t^2\sum_i\frac{(q_i-p_i)^2}{p_i}.
$$

Thus even a small change can have a first-order entropy effect while its KL cost starts at second order.

## When does it help the membership forecast?

In the membership experiment the entropy gap is an input. Both token distributions used for scoring, inside and outside memory, are held fixed across the compared forecasts. Let $m,n$ be the old and new probabilities of a hit, both strictly between zero and one. Let $h$ be the observed hit indicator and $d=\operatorname{logit}(n)-\operatorname{logit}(m)$. The exact reduction in token log loss is

$$
(h-m)d-D\big(\mathrm{Bern}(m)\Vert\mathrm{Bern}(n)\big).
$$

Averaged over examples, the update must align with the old prediction errors strongly enough to pay its KL cost. This divergence compares **hit probabilities**. The divergence in the entropy identity compares **tokens within memory**. If a fit changes other coefficients, use the entire logit change for $d$. A gain from a refit alone does not identify the causal effect or conditional mutual information of the entropy feature.

The proof checks 17 statements with Lean 4.23.0 and Mathlib v4.23.0. Run `lake env lean -DwarningAsError=true EntropyGap.lean`. The formulas concern exact probabilities. Empty memory sets, masked outcomes and numerical clipping require separate handling.

[Reflect the entropy feature while holding every weight fixed](GAP_INTERVENTION.md) · [How the reader changes under a shift in the data](FINITE_SHIFT.md)

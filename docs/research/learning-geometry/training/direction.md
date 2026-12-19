# What does a vote residual measure?

Let $v$ contain the fractions of the three votes, $p$ the original next-token probabilities, and $y$ the observed token. At strength $a$ the probability of class $i$ is

$$
p_a(i) = \frac{p(i) e^{a v_i}}{\sum_j p(j)e^{a v_j}}.
$$

When the correct answer receives a smaller share of votes than the model's own probability-weighted average, the vote initially lowers that answer's probability. The exact derivative gives the size and sign of the effect.

$$
s(a) = \frac{d}{da}\log p_a(y) = v_y - \sum_i p_a(i)v_i,\qquad
s'(a) = -\operatorname{Var}_{p_a}(v) \leq 0.
$$

Thus the residual is a signed local slope of the correct answer's log probability. Its spread need not identify a better setting. For a full-strength vote, the saving lies between the endpoint slopes,

$$
s(1)\leq \log p_1(y)-\log p_0(y)=\int_0^1 s(a)\,da\leq s(0).
$$

We check this bound with byte-normalized sums for every model, start and panel. Changing training may change the starting distribution. A slope on one model does not in general order the starting losses of two models.

## Equal mistakes can look perfectly concentrated

Consider four separate sources, three possible tokens, the same two-to-one vote $v=(2/3,1/3,0)$ and observed middle token on every row. Model A always predicts $(.75,.20,.05)$. Model B alternates between $(.15,.80,.05)$ and $(.05,.80,.15)$.

| Model | Directional residual | Mean squared residual | Log loss | Pair score at σ = 1/12 | Anchored similarity at σ = 1/12 |
| --- | --- | ---: | ---: | ---: | ---: |
| A | Constant −7/30 | .054444 | 1.6094 | 0 | .01984 |
| B | Equal ±1/30 | .001111 | .2231 | .10377 | .92312 |

The pair score prefers A because every residual equals every other residual. Translating all residuals by a constant leaves their differences unchanged. The anchored score rewards proximity to zero and selects B here. It can also miss other errors because it measures one direction of the full probability vector. A degenerate vote shared equally across classes would give a zero slope for every possible prediction.

## Efficient finite calculation

For active query $i$ write $g_i$ for the host or publication day and $s_i$ for its slope. Define $M=n^2-\sum_g n_g^2$ ordered cross-source pairs. The unnormalized Gaussian pair potential is

$$
V_\sigma = \frac1M \sum_{g_i\ne g_j} e^{-(s_i-s_j)^2/(4\sigma^2)},\qquad H_\sigma=-\log V_\sigma.
$$

The anchored similarity $A_\sigma=\frac1n\sum_i e^{-s_i^2/(2\sigma^2)}$ uses all active positions once. Hit frequency and residual scale may affect both statistics. The bandwidth is held fixed. Neither expression is a measure of how much information the model learned.

The potential can be computed without storing all pairwise distances. Periodize the Gaussian at period $L=8$. Its Fourier coefficients are the Gaussian integral over the real line divided by $L$,

$$
c_k=\frac{2\sqrt{\pi}\sigma}{L}\exp[-(2\pi\sigma k/L)^2].
$$

Set $U_{g,k}=\sum_{i:g_i=g} e^{2\pi \mathrm{i}k s_i/L}$. The cosine sum over ordered cross-source pairs is $|\sum_g U_{g,k}|^2-\sum_g |U_{g,k}|^2$. Hence

$$
V_\sigma \simeq c_0 + \frac{2}{M}\sum_{k=1}^{K} c_k\left(|\sum_g U_{g,k}|^2-\sum_g|U_{g,k}|^2\right).
$$

The kernel approximation is deterministic. Since $s_i\in[-1,1]$, the omitted periodic-image contribution is bounded above by $2\sum_{j\ge1}\exp[-(8j-2)^2/(4\sigma^2)]$. Positive and negative Fourier tails contribute at most $2\sum_{k>K}c_k$. In each series the ratio of consecutive terms decreases, so the first omitted term divided by one minus the first ratio bounds each one-sided tail. In exact arithmetic the combined absolute kernel error is below $10^{-26}$ for the two chosen widths with 120 and 30 positive terms. This bound concerns the potential before taking its logarithm. Floating-point checks use direct pairwise sums on synthetic inputs and fixed row subsets.

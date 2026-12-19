# What can an output bias fit?

A shared vocabulary bias can fit **any strictly positive token distribution** as the mean prediction across a fixed, finite collection of contexts with full support. The bias is unique up to adding the same constant to all coordinates. A target with a zero entry cannot be matched by finite biases.

This result separates matching the overall token frequencies from assigning the right token to a given context. It covers an unrestricted vocabulary bias with the model frozen.

## Setup

Take finite nonempty sets of rows and tokens. Write $p_i(v)>0$ for the fixed baseline probabilities and $\mathbb E_i$ for the uniform average over rows. For a bias $b$ and target distribution $t$, set

$$
Z_i(b)=\sum_v p_i(v)e^{b_v},\qquad
q_{i,b}(v)=\frac{p_i(v)e^{b_v}}{Z_i(b)},\qquad
F(b)=\mathbb E_i\log Z_i(b)-\langle t,b\rangle.
$$

Natural logarithms give nats per row. The smoothed target $t=(1-\rho)e+\rho\,\mathbb E_i p_i$ uses the empirical frequency distribution $e$. For $0<\rho\le1$, the target is normalized and strictly positive even for tokens with zero empirical counts.

## Finite changes

Write $\mu_b=\mathbb E_i q_{i,b}$. For any finite biases $b,c$,

$$
F(c)-F(b)=\mathbb E_i D_{\rm KL}(q_{i,b}\Vert q_{i,c})
 +\langle \mu_b-t,c-b\rangle .
$$

To see the direction of the divergence, take the log ratio of the fitted row at $b$ to the row at $c$. The baseline probabilities cancel. Averaging under the first row gives the change in log normalizer minus the expected change in bias. Summing across rows yields the identity.

When $\mu_b=t$, the linear term vanishes. Every alternative costs exactly the average forward KL. This is nonnegative and zero precisely when $c_v=b_v+k$ for one common $k$. At an approximate match the linear term remains.

## Derivatives and existence

Along a line $b+x d$, with $u=b+xd$,

$$
\frac{dF}{dx}=\langle\mu_u-t,d\rangle,\qquad
\frac{d^2F}{dx^2}=\mathbb E_i\,{\rm Var}_{q_{i,u}}(d).
$$

The variance is zero precisely for a constant direction. A global minimum forces every directional derivative to vanish. Testing individual coordinates then gives $\mu_b=t$. The finite-change formula proves the converse.

For existence, subtract the largest bias so that $u_m=0$ and all other coordinates are nonpositive. This leaves $F$ unchanged. If $F(u)\le F(0)$, then for each $v$,

$$
\frac{\mathbb E_i\log p_i(m)-F(0)}{t_v}\le u_v\le0.
$$

Indeed $Z_i(u)\ge p_i(m)$, and each $-t_vu_v$ is a nonnegative contribution to the total penalty. Taking the smallest log-probability average over the finitely many possible maximizing tokens yields a compact box containing the centered candidates at least as good as zero. Continuity gives a minimum there, hence a global minimum. Conversely every tilted distribution has positive entries summing to one.

## Checked scope

| File | Key statements |
|---|---|
| [Tilt.lean](Tilt.lean) | Normalization, positivity, translation invariance and smoothing |
| [Excess.lean](Excess.lean) | KL sign, equality, exact change with residual, uniqueness at a match |
| [Motion.lean](Motion.lean) | Line derivative, stationarity and minimizer equivalences |
| [Curvature.lean](Curvature.lean) | Second line derivative and its exact null directions |
| [Attainment.lean](Attainment.lean) | Compact bound, existence, smoothed target and necessary and sufficient support condition |

The results concern real arithmetic, fixed rows, uniform row weights and the displayed objective. A penalty on $b$, a restricted bias family or a changing model requires separate analysis. No bound on convergence speed, finite-precision solution error or performance on new data follows from these statements.

For a clean build, use Lean 4.23.0 with built Mathlib v4.23.0 and its dependencies on LEAN_PATH. Run **bash proof.sh** here or invoke the script from a compatible Lake environment. LEAN_BIN may point to a specific Lean executable. The checker treats warnings as errors and matches all 55 theorem names to axiom reports. It permits only propext, Classical.choice and Quot.sound.

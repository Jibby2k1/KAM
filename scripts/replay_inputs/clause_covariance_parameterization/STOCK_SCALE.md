# Shared stock and the scale of a strict pair decision

Let $m_1,m_2$ be oriented, learned branch margins on the two layouts of one family. Both comparisons use the same stock margin $S$, oriented by the correct label, and the same gain $a\ge0$. Assume $S\sim N(0,\sigma^2)$ with $\sigma>0$, independently of the branch margins after conditioning on the frozen fit and generated family. An underlying centered Gaussian drawn independently of the label has the same law after multiplying by the label sign.

With $h=\min(m_1,m_2)$, the two strict tests are one open threshold:

$$
\{S+am_1>0,\ S+am_2>0\}=\{S>-ah\}.
$$

The conditional success probability is therefore $\Phi(ah/\sigma)$, with $\Phi$ the standard-normal CDF. The same stock draw serves both comparisons. A positive joint rescaling of the branch gain and stock standard deviation preserves this probability.

For a family distribution or the empirical mean of fixed families, let $A(a)=\mathbb E\,\Phi(ah/\sigma)$. The limiting probability is

$$
A_\infty=\Pr(h>0)+\tfrac12\Pr(h=0).
$$

This follows from the two Gaussian limits and bounded convergence. When $h=0$, the stock comparison remains $S>0$ at every finite gain. The half contribution uses the retained centered stock distribution. With stock set to zero, a strict tie contributes zero instead.

## A two-family gain curve can rise and then fall

Use two equally weighted families with layout margins $(2,3)$ and $(-1,1)$ and set $\sigma=1$. Their minimum margins are $2$ and $-1$. Then

$$
A(a)=\tfrac12[\Phi(2a)+\Phi(-a)],\qquad
A'(a)=\tfrac12\varphi(a)[2e^{-3a^2/2}-1].
$$

The rate grows strictly up to $a=\sqrt{2\log 2/3}$ and then falls strictly. Both $A(0)$ and $A_\infty$ are $1/2$. The maximum is approximately $58.07\%$ even though the scorer direction never changes. The contrast between correcting poorly scaled positive margins and entrenching negative margins explains the two opposite effects of gain. A cohort whose minimum margins are all nonnegative has monotone nondecreasing expected accuracy. An all-nonpositive cohort has monotone nonincreasing expected accuracy.

## Bound the gap to the scale limit

Writing $\overline\Phi=1-\Phi$, the exact signed difference is

$$
A_\infty-A(a)=\mathbb E\,[\operatorname{sgn}(h)\,\overline\Phi(a|h|/\sigma)\,\mathbf{1}_{h\ne0}].
$$

For any $\delta>0$, split on small nonzero margins and large margins:

$$
|A_\infty-A(a)|
\le \tfrac12\Pr(0<|h|\le \delta)
+\overline\Phi(a\delta/\sigma)\Pr(|h|>\delta)
\le \tfrac12\Pr(0<|h|\le \delta)
+\tfrac12 e^{-a^2\delta^2/(2\sigma^2)}\Pr(|h|>\delta).
$$

For $z\ge0$, the exponential bound uses
$\overline\Phi(z)=\int_0^\infty\varphi(t+z)\,dt
\le e^{-z^2/2}\int_0^\infty\varphi(t)\,dt$.
This separates the observed mass near the strict crossing from the Gaussian tail. Report exact ties by themselves. Positive and negative margins can cancel in the signed expected gap.

## Diagnose scale and geometry without training new weights

The frozen covariance score has an effective matrix $M_t$ at age $t$. With the same pair-difference matrices $D_{ij}$ for family $i$ and layout $j$, write $M_t=\rho_t U_t$, $\rho_t=\|M_t\|_F$, and $h_i(U_t)=\min_j u_i\langle U_t,D_{ij}\rangle_F$. For each pair of registered early and terminal ages, evaluate the four norm–direction combinations $A(\rho_r,U_c)$ with the original fit, presentations, and family set. Use continuous stock integration under the known generator or compare represented strict outcomes at the original shared stock draw using these same cross-combinations. Report both and keep numerical tie checks. Handle a zero-norm matrix as the stock-only score with undefined direction.

The norm contrast averages the two changes in $\rho$ at fixed $U$. The direction contrast averages the two changes in $U$ at fixed $\rho$. Their sum is the observed diagonal change, and their difference-in-differences measures whether a norm change helps more under one direction. A gain sweep frozen in advance can additionally report signed margin mass near zero, theoretical scale limit, and finite tail bound. A scale effect follows when a norm replacement changes success at frozen direction. It is a counterfactual evaluation of fitted weights under fixed inputs.

Changing $U$ changes its full direction, including more than its teacher angle. With a known unit teacher $T$, write $U=\cos\theta\,T+\sin\theta\,V$, with $V$ unit and perpendicular to $T$. To estimate the contribution of angle alone, substitute the early and terminal $\theta$ values at fixed norm **and fixed $V$**, then report the same crossing for each preregistered frozen residual reference with nonzero norm. Treat the parallel and antiparallel cases as zero-residual endpoints. The expected-accuracy comparison is conditional on the specified independent Gaussian generator. The direct intervention at observed stock can be reported even when that model for stock is unsuitable. Preserve whole-family pairing across layouts, ages, and replacements and show each fixed fit.

[Lean certificate](../../../docs/research/ClauseStockScale.lean) checks the strict threshold, sign/scale invariance, abstract monotone/symmetric CDF identities, and an exact nonmonotone finite witness using uniform stock. The Gaussian law and tail are established analytically above.

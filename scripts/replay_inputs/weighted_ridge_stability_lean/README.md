# E555 degree-weighted ridge stability on coherent signed graphs

A finite weighted rank-one squared-ridge problem admits an explicit small-perturbation certificate for observed edge products. The certificate applies to any factor assignment with perturbed objective at most that of the uniform signed reference. A global minimizer qualifies when one exists.

## Model

The vertices may be split into two factor banks. Each edge $e=(i,j)$ has weight $w_e\ge 0$ and observed sign $y_e=s_i s_j$, where each $s_i$ is $+1$ or $-1$. Write $u_i=s_i x_i$ for the oriented factor, $d_i$ for weighted degree, $W=\sum_e w_e$, and $T=\sum_i d_i u_i^2$. The Lean edge table counts each endpoint occurrence and allows duplicate edges. Isolated vertices contribute zero to all weighted bounds. The half-product result is informative when all assessed weights have a positive lower bound.

The stock loss in oriented coordinates is

$$
F_\rho(u)=\frac12\sum_{e=(i,j)}w_e(u_i u_j-1)^2+\frac{\rho}{2}T.
$$

The per-vertex ridge coefficient is $\rho d_i$ under the convention that the ridge term includes $1/2$. The perturbed objective is

$$
\widetilde F(u)=F_\rho(u)+\frac12\sum_i\delta_i u_i^2,
\qquad |\delta_i|\le\epsilon d_i,\quad 0\le\epsilon<\rho<1/2.
$$

For $c=1-\rho$, $u_{0,i}=\sqrt c$ gives the reference. In the original coordinates it is $x_{0,i}=s_i\sqrt c$.

## Exact certificate

The degree identity gives $\sum_i d_i f_i=\sum_{e=(i,j)}w_e(f_i+f_j)$ for any $f$. The weighted stock square completion yields the exact optimum $F_\rho(u_0)=W(\rho-\rho^2/2)$ and gap

$$
D=F_\rho(u)-F_\rho(u_0)
 =\frac12\sum_{e=(i,j)}w_e(u_i u_j-c)^2
  +\frac\rho2\sum_{e=(i,j)}w_e(u_i-u_j)^2.
$$

The same result gives an optimizer on irregular weighted graphs under degree-proportional ridge.

If $\widetilde F(u)\le\widetilde F(u_0)$, positivity of the perturbed ridge gives $T\le\bar T=2\widetilde F(u_0)/(\rho-\epsilon)$. The objective comparison also gives $D\le(\epsilon/2)\sum_i d_i|u_i^2-c|$. Bounding $|u_i^2-c|$ by $|u_i u_j-c|+|u_i||u_i-u_j|$ on each edge and applying weighted Cauchy–Schwarz twice gives

$$
D\le\epsilon\sqrt D\left(\sqrt{2W}+\sqrt{T/\rho}\right)
\quad\Longrightarrow\quad
D\le\epsilon^2\left(\sqrt{2W}+\sqrt{\bar T/\rho}\right)^2.
$$

If the last bound is strictly below $w_{\min}(1/2-\rho)^2/2$, every observed oriented product satisfies $y_e x_i x_j>1/2$. An edge at or below one half would contribute at least this much to the residual sum by itself. The bound uses the perturbation and reference value only. That reference value can be computed as $W(\rho-\rho^2/2)+c\sum_i\delta_i/2$.

For fixed weights and $\rho$, the gap bound is $O(\epsilon^2)$ as $\epsilon\to0$. This order is attained under uniform shrinkage $\delta_i=-\epsilon d_i$. In that case square completion for $\rho-\epsilon$ gives a minimizer with every oriented product $1-\rho+\epsilon$ and exact original gap $W\epsilon^2/2$. The numerical bound itself can be conservative. The certificate controls observed products at an objective-qualified candidate. Optimizer invariance, convergence, unobserved products, and uniqueness of factors require separate hypotheses.

## Replay

- [WeightedRidgeStability.lean](WeightedRidgeStability.lean) implements finite degree incidence, weighted completion, explicit perturbation bounds, and the signed half-product certificate.
- [RegularRankOneRidge.lean](RegularRankOneRidge.lean) is the exact E531 dependency. The new proof uses its scalar square-completion lemma.
- [fixture_e555.py](fixture_e555.py) checks 192 generated irregular graph cases with exact rational arithmetic and rigorous upward dyadic square-root bounds. The named examples cover coherent negative labels, an isolate, a zero gap, the quadratic order, and equality at the one-edge threshold.
- [lean-audit.txt](lean-audit.txt) records the axiom dependencies of the 14 new public theorems. The inherited module is compiled separately and excluded from this count.

Run the source-only replay with Lean 4.23.0 and built Mathlib at commit 37df177aaa770670452312393d4e84aaad56e7b6.

    ./check.sh /path/to/mathlib /path/to/lean/bin/lean python3

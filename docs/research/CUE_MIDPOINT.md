# What does the halfway forecast reveal?

The midpoint of two probability forecasts can beat both endpoints on average. For each target word the midpoint lies between the two predictions. Log loss penalizes a very low probability more strongly than it rewards an equally large increase, so a blend can soften costly mistakes.

[Lean proof](CueMidpoint.lean) · [Compiler and axiom audit](CueMidpoint.audit)

## A gain that measures disagreement

Let $a_i=q_{0i}>0$ and $b_i=q_{1i}>0$ be probabilities assigned to the **same observed word** on row $i$. Fix nonnegative weights summing to one so $\mathbb E$ means a finite weighted average. For $0\le t\le1$, define

$$
G(t)=\mathbb E\log\frac{(1-t)a_i+t b_i}{a_i},
\qquad r_i=\frac{b_i-a_i}{b_i+a_i}.
$$

Here $t$ mixes predicted probabilities. For two gates with common fixed components it also mixes their copy shares. Averaging parameters or logits can yield a different forecast.

The **midpoint bonus** compares the midpoint’s score with the average of the two endpoint scores. Since $1-r_i^2=4a_i b_i/(a_i+b_i)^2$,

$$
J=G(1/2)-\tfrac12G(1)
=\mathbb E\log\frac{(a_i+b_i)/2}{\sqrt{a_i b_i}}
=-\tfrac12\mathbb E\log(1-r_i^2).
$$

This is the classical arithmetic versus geometric mean gap on the log scale. It is symmetric under exchanging forecasts, so it cannot tell us which endpoint is better. The midpoint beats both exactly when $J>|G(1)|/2$.

## Recovering a bound from aggregate scores

Write $x_i=r_i^2\in[0,1)$. Tangent bounds for log give $x\le-\log(1-x)\le x/(1-x)$. Thus

$$
\frac{\mathbb E[r_i^2]}{2}\ \le\ J\ \le\
U=\mathbb E\!\left[\frac{r_i^2}{2(1-r_i^2)}\right]
=\frac{G'(0)-G'(1)}8.
$$

The denominator **stays inside the expectation**. Subtract the two target-level slopes $(b_i-a_i)/a_i$ and $(b_i-a_i)/b_i$. Their difference is $(b_i-a_i)^2/(a_i b_i)$, giving the last equality.

A tighter upper bound on $-\log(1-x)$ is the average of $x$ and $x/(1-x)$. Indeed,

$$
F(x)=(1-x)^{-1}-(1-x)+2\log(1-x)
$$

satisfies $F(0)=0$ and $F'(x)=[x/(1-x)]^2\ge0$. Rearranging and averaging gives

$$
\boxed{4J-2U\ \le\ \mathbb E[r_i^2]\ \le\ 2J}.
$$

Use nats before taking square roots. If the lower bound is negative, use zero. Only the two gains and two endpoint slopes are needed.

## A post-hoc reading of the peak gate

In the held comparison on *The Appendix*, both gates mixed the same native decoder and edited memory votes. The reference used the entropy of the learned memory conditional and its disagreement with the native conditional. The replacement, recorded as **raw.peak**, used the maximum vote probability and the sum of squared vote probabilities. We compare those two refitted gates. The midpoint was a prespecified diagnostic. This interpretation was developed after inspecting the results.

Each seed scored the same 120,597 targets across 84 dates. We weight targets equally within each seed and the three seeds equally. Entries are **millinats per target**, with slopes taken per unit change in $t$.

| Seed | $G(1)$ | $G(1/2)$ | $G'(0)$ | $G'(1)$ | $J$ | $U$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1101 | 1.57710 | 3.92901 | 15.04486 | −11.87576 | 3.14046 | 3.36508 |
| 1102 | 1.60404 | 3.98840 | 15.22857 | −12.10014 | 3.18639 | 3.41609 |
| 1103 | 2.00140 | 4.13923 | 15.37643 | −11.51950 | 3.13853 | 3.36199 |
| Mean | 1.72751 | 4.01888 | 15.21662 | −11.83180 | 3.15513 | 3.38105 |

The midpoint gained **4.01888** over the reference and **2.29137** over the peak forecast. The bonus was **3.15513**, or 93.32% of the slope-based upper bound. In nats, $J=0.003155127502$ and $U=0.003381052679$. With outward rounding,

$$
0.00585840\le\mathbb E[r_i^2]\le0.00631026,\qquad
7.6540\%\le\sqrt{\mathbb E[r_i^2]}\le7.9438\%.
$$

This percentage describes the root mean square of the **observed-word probability difference divided by the sum of both probabilities**. It measures neither probability points nor changes in copy share. The interval follows algebraically from sample averages and has no sampling confidence level. It does not select a blend, establish an optimum at one half, or imply improvement on new text.

## An additional slope certificate

For $|r|<1$, let $\operatorname{atanh}r=\tfrac12[\log(1+r)-\log(1-r)]$. The proof also checks

$$
\left|2r-3\operatorname{atanh}r+\frac{r}{1-r^2}\right|
\le \frac{r^2}{1-r^2}+\log(1-r^2).
$$

Call the signed expression on the left $h(r)$ and the right side $g(r)$. Both start at zero. Their derivatives satisfy $g'(r)=2r^3/(1-r^2)^2$ and $h'(r)=r g'(r)$. On $[0,1)$ both $h$ and $g-h$ are nondecreasing. Odd symmetry of $h$ and even symmetry of $g$ cover negative $r$.

## Verification

Lean 4.23.0 with Mathlib v4.23.0 verifies 19 statements, including the weighted identity, the relation to the endpoint slope formulas, the refined second-moment bounds and the scalar slope certificate. The audit uses warnings as errors and lists only standard axioms. The numerical substitution is separate. The reported means were checked against the three per-date score records before rounding. These finite calculations require no independence assumption and do not estimate population mutual information.

[Use this inequality to locate the optimal blend on the observed segment](CUE_OPTIMUM.md) · [Check the held data](GATE_CUES.md)

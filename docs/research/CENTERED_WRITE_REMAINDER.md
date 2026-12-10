# A coupled write bound centered on the original attention weights

Let $p$ be the original dot softmax and $g_i$ the effective key vectors. The projected values are $x_i$, with original write $\mu=E_p[x]$. A displacement $h$ gives centered score changes $d_i=\langle h,g_i-E_p[g]\rangle$. Centering subtracts a common logit, so it preserves the softmax and gives $E_p[d]=0$.

The new write minus the original is
$$
\frac{E_p[(x-\mu)d]+E_p[(x-\mu)(e^d-1-d)]}{E_p[e^d]}.
$$
The denominator is at least one by $e^d\ge 1+d$. The first numerator term retains the coupling through a shared $h$. For $\|h\|\le \epsilon$ it is at most $\epsilon\|\operatorname{Cov}_p(x,g)\|_*$ in the dual norm. For the remainder set $b_i=\epsilon\|g_i-E_p[g]\|_*$. The exponential Taylor remainder is nonnegative and at most $b_i^2e^{b_i}/2$ by the integral remainder formula. Values below $\mu$ give a nonpositive contribution. Combining these facts yields
$$
\mu_{\mathrm{new}}-\mu \le
\epsilon\|\operatorname{Cov}_p(x,g)\|_*+
\sum_i p_i(x_i-\mu)_+\frac{b_i^2 e^{b_i}}2 .
$$
Both terms on the right are nonnegative. This makes a one-sided bound valid whether the actual numerator is positive or negative. It applies to every displacement in the ball, including all rank-preserving displacements. An outward implementation uses upper probability endpoints, a lower payoff mean and rectangular enclosures of the mean key. The analytic expression holds for any norm. The replay uses Euclidean queries.


## Opened model replay

The replay repeats the same 20 SmolLM2 rows, direction and 1% query radius as the earlier [score-box comparison](SCORE_BOX_SUPPORT.md). Every prior endpoint reproduced exactly. The new bound was tighter than both comparators on all 20 rows.

| Reference allowance | Minimum new/reference | Median | Maximum |
| --- | ---: | ---: | ---: |
| Independent score box | 27.36% | 47.96% | 68.63% |
| Original Taylor | 11.90% | 17.81% | 36.62% |
| Generic diameter | 2.63% | 5.01% | 13.13% |

The remainder's share of the total allowance fell from a median 85.31% under the diameter-based Taylor formula to 11.82% under the centered formula. The implementation also passed 23,040 sampled displacement checks on synthetic banks. Lean 4.23 checked the normalizer inequality, the one-sided payoff step and the division step. The exponential remainder estimate in the derivation is analytic. [Lean source](CenteredWriteRemainder.lean) · [Compiler and axiom audit](CenteredWriteRemainder.audit)

These are bounds on possible dot writes. The replay used factual prompts without radial interventions or answer comparisons. It gives no estimate of radial separations or prediction effects on held articles.

[Rank-aware upper and feasible dot lower bounds on the same rows](RANK_BALL_BRACKET.md)

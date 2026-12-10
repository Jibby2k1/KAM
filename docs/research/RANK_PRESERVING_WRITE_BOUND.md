# How far can a fixed-key attention write move?

Let $p$ be a dot softmax row, $q$ the row after score changes $\delta_i$, and $R=\max_i\delta_i-\min_i\delta_i$ on legal keys. Keep the legal-key mask, values and output projection fixed. The normalization used here is $\operatorname{TV}(p,q)=\tfrac12\sum_i|p_i-q_i|$.

The spread $R$ is the Hilbert distance of these two positive rows. Its sharp total variation bound is $\operatorname{TV}(p,q)\le \tanh(R/4)$. [Cohen and Fausti, *Hyperbolic contractivity and the Hilbert metric on probability measures*](https://arxiv.org/abs/2309.02413)

For fixed projected values $v_i$ with diameter $D=\max_{i,j}\|v_i-v_j\|$, the corresponding write bound is
$$
\left\|\sum_i(q_i-p_i)v_i\right\| \le D\tanh(R/4).
$$
In a scalar direction, $D$ is the range of the projected values along that direction. The same inequality holds for rank-preserving edits. Clipping a radial tilt reduces its row spread linearly in the applied strength, so the bound can use the actual clipped edit.

## Finite-row derivation

Let $a_i=\exp(\delta_i)$, $m=\min_i a_i$, $M=\max_i a_i$, and $t=\sum_i p_i a_i$. Then $q_i=p_i a_i/t$. Constant tilts leave the row unchanged. For $M>m$, convexity bounds $(a-t)_+$ on $[m,M]$ by the chord $(a-m)(M-t)/(M-m)$. Averaging and dividing by $t$ gives
$$
\operatorname{TV}(p,q)
=\frac{\sum_i p_i(a_i-t)_+}{t}
\le \frac{(t-m)(M-t)}{t(M-m)}
\le \frac{\sqrt M-\sqrt m}{\sqrt M+\sqrt m}.
$$
The last step uses $t+mM/t\ge 2\sqrt{mM}$. For the write, partition the signed weight change into its positive and negative parts. Both carry mass $\operatorname{TV}(p,q)$. After normalizing, they represent two points in the convex hull of the values. Its diameter is at most $D$.

The coefficient is sharp over unrestricted tilts. Use two endpoints with $t=\sqrt{mM}$ and assign values at distance $D$. That two-key construction reverses rank. Exact rank preservation admits a smaller coefficient for two keys, while sufficiently long rows can still attain the unrestricted bound.

## What exact rank preservation buys

For two keys with the same strict winner, let $r>1$ be the smaller of its odds before and after the edit. Their ratio is $k=\exp(R)\ge 1$. The total variation is the difference between the winner's two probabilities,
$$
\frac{kr}{1+kr}-\frac{r}{1+r}
\le \frac{k-1}{2(k+1)}=\tfrac12\tanh(R/2).
$$
After clearing the positive denominators, the gap is proportional to $(k-1)(r-1)(kr-1)$. For $k>1$, the bound is approached as $r$ decreases to one. The winner stays strictly ahead in every row along the approach. Thus the sharp constant is a supremum. If both rows tie, the change is zero. Multiplying by the value distance gives the sharp two-key write bound.

With sufficiently many keys the original bound is attainable even with every rank and tie preserved. Write $c=\exp(R/2)>1$ and take an integer $n>c$. Give one key mass $c/(1+c)$ and distribute the other $1/(1+c)$ over $n$ keys. Tilt the single key by $1$ and the group by $c^2$. The group and singleton exchange their **total** masses, giving $\operatorname{TV}=(c-1)/(c+1)$. The singleton stays above every group member because each group member can start below $1/[c(1+c)]$. This is feasible since $n>c$. Common scaling preserves every within-group rank and tie. The group can have strictly distinct masses by perturbing an equal allocation without moving any member above that threshold. Assigning one value to the singleton and another to the group also attains the write bound.

For example, with $R=\log 4$, the two-key supremum is 0.30 of the value distance. Four keys can move the write by one-third of that distance at exactly the same score spread. This rules out using the two-key coefficient as a universal correction for rank matching.

| Key | Dot weight | Tilted weight |
| --- | ---: | ---: |
| 1 | 2/3 | 1/3 |
| 2 | 1/8 | 1/4 |
| 3 | 1/9 | 2/9 |
| 4 | 7/72 | 7/36 |

In this four-key example, the order is unchanged and one-third of the probability mass moves from the first key to the other three.

## Local dot reachability

Let $g_i$ be the effective dot score vector of key $i$ after applying the head metric and scale. A query displacement $h$ changes score $i$ by $h^\top g_i$. For any $\|h\|\le\epsilon$, the score spread is at most $\epsilon\max_{i,j}\|g_i-g_j\|_*$, using the dual norm. Using this spread in the write bound gives an envelope for every query in the ball, including the rank-preserving queries. A radial write that exceeds the envelope in a fixed direction lies outside the local dot write set. A write inside the envelope leaves reachability unresolved. This is a sufficient certificate that can be checked without the constrained optimizer. A reachability certificate alone gives no evidence about downstream answer accuracy.

The finite-row derivation is analytic. Exact rational fixtures checked 8,000 rows, 216,000 scalar writes, and an equality case. Lean 4.23 verified the two-key identity and sign, the hinge bound, and the two algebraic envelopes, and the four-key equality fixture, with warnings treated as errors and only standard axioms. [Lean proof](RankPreservingWrite.lean) · [Compiler and axiom audit](RankPreservingWrite.audit)

[Row-specific refinement and opened development replay](SCORE_BOX_SUPPORT.md)

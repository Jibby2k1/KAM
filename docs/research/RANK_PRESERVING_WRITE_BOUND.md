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

The coefficient is sharp over unrestricted tilts. Use two endpoints with $t=\sqrt{mM}$ and assign values at distance $D$. That construction can reverse rank. Sharpness within the rank-preserving subset is a separate question.

## Local dot reachability

Let $g_i$ be the effective dot score vector of key $i$ after applying the head metric and scale. A query displacement $h$ changes score $i$ by $h^\top g_i$. For any $\|h\|\le\epsilon$, the score spread is at most $\epsilon\max_{i,j}\|g_i-g_j\|_*$, using the dual norm. Using this spread in the write bound gives an envelope for every query in the ball, including the rank-preserving queries. A radial write that exceeds the envelope in a fixed direction lies outside the local dot write set. A write inside the envelope leaves reachability unresolved. This is a sufficient certificate that can be checked without the constrained optimizer. A reachability certificate alone gives no evidence about downstream answer accuracy.

The finite-row derivation is analytic. Exact rational fixtures checked 8,000 rows, 216,000 scalar writes, and an equality case. Lean 4.23 verified the two-key identity and sign, the hinge bound, and the algebraic envelope, with warnings treated as errors and only standard axioms. [Lean proof](RankPreservingWrite.lean) · [Compiler and axiom audit](RankPreservingWrite.audit)

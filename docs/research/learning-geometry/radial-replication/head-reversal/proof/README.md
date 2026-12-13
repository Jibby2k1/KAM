# What reversing a matched edit reveals

Take a document and one layer. Let $F(v)$ be the loss after adding the sequence of [matched displacements](../../head-matching/proof/README.md) to the projected attention output. The baseline is $F(0)$. The reverse experiment subtracts that sequence, keeping the reader fixed. This is separate from swapping the two documents' roles.

## Two exact measurements per head

Write $C(v)=F(v)-F(0)$ for the cost, positive when the edit hurts. Split it into

$$
O(v)=\frac{C(v)-C(-v)}{2},\qquad
E(v)=\frac{C(v)+C(-v)}{2}.
$$

The directional or odd part $O$ changes sign on reversal. The symmetric or even part $E$ stays fixed. The two observed costs are $E+O$ and $E-O$. Both directions hurt exactly when $E>|O|$. A positive average alone is insufficient.

Take the least-local edit $v$ and most-local edit $w$. Denote their forward cost gap by $G_+$ and reverse gap by $G_-$. Let $\Delta O=O(v)-O(w)$ and $\Delta E=E(v)-E(w)$. Then

$$
G_+=\Delta E+\Delta O,\quad G_-=\Delta E-\Delta O,
\qquad G_+G_-=(\Delta E)^2-(\Delta O)^2.
$$

The gap reverses sign exactly when $|\Delta O|>|\Delta E|$. Compute components from paired means or average the components using the same weights. The identities hold either way, including for log rank.

## An example with two unit edits

Set $F(x,y)=(1+x)^2+2y^2$. The baseline is one. Lean checks the following values.

| Edit | Forward cost | Reverse cost | Odd | Even |
|---|---:|---:|---:|---:|
| $(1,0)$ | 3 | −1 | 2 | 1 |
| $(0,1)$ | 2 | 2 | 0 | 2 |
| First minus second | 1 | −3 | 2 | −1 |

The first edit looks worse in the forward comparison. The second has the larger symmetric cost. Direction and symmetric sensitivity can favor different heads even at equal length.

## When do gradient and curvature explain the measurements?

Write $g$ for the linear response at baseline and $H$ for a bilinear second-order response. Define the remainder exactly by $R(v)=C(v)-g(v)-H(v,v)/2$. Then

$$
O(v)-g(v)=\frac{R(v)-R(-v)}{2},\qquad
E(v)-\tfrac12 H(v,v)=\frac{R(v)+R(-v)}{2}.
$$

If all four remainders are bounded by $K r^3$ for matched sequence norm $r$, then $\Delta O$ differs from $g(v-w)$ by at most $2Kr^3$. The same tolerance applies to $\Delta E$ versus $[H(v,v)-H(w,w)]/2$. An odd cubic term cancels from $E$. If the residual after removing it is bounded by $K_4 r^4$ in each direction, the per-head even error is at most $K_4 r^4$.

The experiment alone cannot identify derivatives. The curves $(1+t)^2$ and $(1+t^3)^2$ both give $0,1,4$ at $t=-1,0,1$. Lean verifies that the first curve has first and second derivatives $2,2$ at zero, while the second has $0,0$. The gradient and Hessian interpretation needs justified remainder bounds. Changes in discrete rank can violate smoothness.

The [implementation](../headmatch.py) casts edited states back to model precision. Exact decompositions apply to the recorded costs. For the idealized opposite edits, if rounding changes forward and reverse costs by at most $a,b$, either component incurs at most $(a+b)/2$ error. A state-norm check alone does not establish loss-error bounds.

## Verification

[Reverse.lean](Reverse.lean) contains 17 verified theorems, including `gap_split`, `reversal_iff`, `matched_bound`, `two_heads` and `ambiguity`. Run `sh proof.sh` with Lean 4.23.0 and matching Mathlib on the Lean path. The [axiom audit](audit.log) was generated with warnings treated as errors.

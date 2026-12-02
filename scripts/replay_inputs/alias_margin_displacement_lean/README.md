# How much must a head move to reverse an alias ranking?

A real dot-product attention head compares two fixed candidate slots, \(A\) and \(B\). The swap changes which slot is correct. Keep the same slot order in both views and write \(d_i=k_{A,i}-k_{B,i}\) and \(m_i=\langle q_i,d_i\rangle\). If scaled scores have correct margins at least \(\delta_0,\delta_1>0\) in their respective views, with positive scales \(s_0,s_1\), then

\[
 \frac{\delta_0}{s_0}+\frac{\delta_1}{s_1}\le \min\{B_Q,B_K,B_M\}.
\]

Define \(\Delta q=q_0-q_1\), \(\Delta d=d_0-d_1\), \(\bar q=(q_0+q_1)/2\), and \(\bar d=(d_0+d_1)/2\). Adding and subtracting one cross score gives two endpoint bounds. Averaging the two expansions gives the midpoint bound.

\[
\begin{aligned}
 B_Q &= \|\Delta q\|\,\|d_0\|+\|q_1\|\,\|\Delta d\|,\\
 B_K &= \|\Delta q\|\,\|d_1\|+\|q_0\|\,\|\Delta d\|,\\
 B_M &= \|\Delta q\|\,\|\bar d\|+\|\bar q\|\,\|\Delta d\|.
\end{aligned}
\]

The signed midpoint identity is exact.

\[
 m_0-m_1=\langle \Delta q,\bar d\rangle+\langle \bar q,\Delta d\rangle .
\]

Each term averages the signed effect of changing its operand in the two possible update orders. A shared shift of both candidate keys cancels in \(d\). With a fixed query, the required change must come from the key difference. Both single-side bounds are attained with real-line margins \(1\) and \(-2\).

In the checked plane example, \(q_0=d_0=(1,1)\), \(q_1=(-1,1)\), and \(d_1=(1,-1)\). The margins are \(2\) and \(-2\), and the signed query and key contributions are \(2\) and \(2\). The midpoint bound attains \(4\), while both endpoint bounds give \(4\sqrt 2\). [Lean proof](AliasMarginDisplacement.lean)

Apply the result to one head's scored vectors after any registered normalization and position encoding. It tracks changes in the two candidate scores. Other rows, heads, values and learned transformations can also determine the model's answer. The earlier alias proof treats unchanged local scores before any mixing. [Exact rowwise invariance](../first_attention_alias_rank_lean/README.md)

## Verification

Lean and Mathlib 4.23.0 compile all ten public theorems with warnings as errors. The independent exact-rational fixture enumerates 6,561 placements, including 576 strict reversals, and checks the three bounds, signed decomposition, scaling and sharp witnesses. [Axiom audit](lean-audit.txt) · [Independent fixture](exact-fixture.json)

```sh
./check.sh /path/to/built/mathlib /path/to/lean python3
```

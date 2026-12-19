# What changes when two earlier rows trade places?

**A later slot gives exactly the same output after one attention block if two visible input rows trade places intact.** At the second block, the earlier slots can carry different histories. Even uniform attention can detect that difference.

## One block

Fix the query at slot $t$ with a nonempty finite set $A$ of permitted positions. Each head computes

$$
w_i=\frac{\exp s(x_t,x_i)}{\sum_{j\in A}\exp s(x_t,x_j)},\qquad
h_t=\sum_{i\in A}w_i v(x_i).
$$

The similarity and value maps are shared across positions. Both can include pointwise processing such as row normalization. A permutation that moves only allowed rows and fixes $t$ permutes the scores within the denominator. The denominator stays constant. Each value moves with its weight, preserving their weighted sum.

This holds separately for every head. A fixed output map applied to the heads receives the same arguments. The residual input $x_t$ is unchanged. Therefore the first residual sum, the pointwise feedforward output and the second residual sum all stay unchanged. [Intact.lean](Intact.lean) checks these statements, including the causal prefix case.

## Two blocks

Use three scalar inputs $a,b,c$, one uniform causal head, identity values, a residual addition and zero feedforward output. The first block gives

$$
\left(2a,\ b+\frac{a+b}{2},\ c+\frac{a+b+c}{3}\right).
$$

Swapping $a,b$ leaves the final coordinate fixed. The first two outputs sum to a different number because the first slot saw only itself. Applying the same block again, the original final output minus its swapped counterpart is exactly $(a-b)/3$. For inputs $(0,1,0)$ and $(1,0,0)$, both first-block final outputs are $1/3$. The second-block outputs are $17/18$ and $23/18$.

[Second.lean](Second.lean) proves the general three-slot difference. A second-block change can arise from causal prefix aggregation alone. It does not identify a learned previous-token detector.

## What the intervention must preserve

If $x_i=u_i+p_i$ combines token and position vectors, exchange both terms together. Moving only tokens changes which token is paired with which position. For instance, with squared scalar values and uniform attention over three slots, exchanging just the first two tokens changes the original minus swapped final output by $2(u_0-u_1)(p_0-p_1)/3$ in a single block.

The proof assumes exact real arithmetic, fixed masks and consistent rowwise processing. A position-specific score bias, a rotation reapplied by slot after the exchange, or slot-specific random masks can break the symmetry. Floating-point reductions can change with summation order. The result concerns the specified later slot and makes no claim that all earlier states stay fixed or that every second block will respond.

## Replay

With Lean 4.23.0 and built Mathlib v4.23.0 on LEAN_PATH, run **bash proof.sh** here. LEAN_BIN may select a specific Lean executable. The script treats warnings as errors and checks all 18 theorem names against their axiom reports. Only propext, Classical.choice and Quot.sound are permitted.

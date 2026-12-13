# What the key penalty changes during learning

The key penalty can turn the gradient while leaving its length unchanged. It can also change its length without turning it. The distinction matters because an identical radial edit acts differently depending on the starting vector.

## From one key to all its queries

Fix one token, one head and a single backward pass. For each visible query $q_i$, let $g_i$ be the upstream derivative with respect to its score for key $k$, including the division by $\sqrt d$ in the derivative. For the 64-dimensional keys in the fixture, divide the incoming derivative by eight. Masked entries have zero derivative.

Hold those weights fixed. Write $b=\sum_i g_i$. The score contribution to the key gradient with the penalty stopped is $x=\sum_i g_i q_i$. With the derivative active it is $y=x-bk$. The exact expansion of the frozen weighted score $S(k)=\sum_i g_i(q_i^T k-\|k\|^2/2)$ is

$$S(k+h)-S(k)=y^T h-b\|h\|^2/2.$$

This verifies the linear term and remainder directly. A zero sum across keys in one softmax row does not imply $b=0$ down a column. For a common translation of all queries and keys by $u$, the live gradient stays fixed and the stopped gradient changes by $bu$ at fixed weights. A radial edit depends on the origin. The combination $x-bk$ cancels that dependence.

## The five first-block interventions

For $s=\|x\|>0$, $t=\|y\|>0$ and $k\ne0$, let $a=y^T k/\|k\|^2$. The tangent plane comprises directions perpendicular to $k$. Let $v$ be the projection of $x$ onto this plane.

| Arm | Incoming gradient | Length | Tangent |
|---|---|---|---|
| B · stopped | $x$ | $s$ | $v$ |
| I · live | $y$ | $t$ | $v$ |
| D · live direction | $(s/t)y$ | $s$ | $(s/t)v$ |
| M · live magnitude | $(t/s)x$ | $t$ | $(t/s)v$ |
| R · reflect live | $y-2ak$ | $t$ | $v$ |

For the swaps, if the direction donor vanishes, return the length donor. A zero requested length yields zero. The safe rule preserves the requested norm in all cases. Angle interpretations exclude zero lengths. With a zero key, reflection leaves the input unchanged.

The swaps rescale even the tangent that the true derivative leaves alone. The factorial interaction in gradient space is exactly $I-D-M+B=(t-s)(y/t-x/s)$. An interaction can thus exist before any training step.

Reflection is the only possible alternative along the key axis that preserves the live norm, and coincides with the original when $a=0$. **The reflected vector has negative dot product with the live gradient precisely when more than half the squared gradient length lies along the key.** Equivalently $2(y^T k)^2>t^2\|k\|^2$. In this regime a step along $-R$ points uphill to first order for the frozen score contribution. For example, $k=(1,0)$, $x=(2,1)$ and $b=4$ give $y=(-2,1)$ and $R=x$. Their lengths agree but $R^T y=-3$.

## How much changed through length and angle?

The exact nonnegative split for nonzero lengths is

$$b^2\|k\|^2=(t-s)^2+\frac{s}{t}\left\|y-\frac{t}{s}x\right\|^2.$$

The first term measures pure length change. The second is $2st(1-\cos\theta)$, which also catches sign reversals. To summarize by step and layer, sum each term over eligible keys before computing shares. Report zero-length counts separately and omit shares when total change vanishes.

These are local identities before shared projection, clipping, AdamW and later changes of state. They establish no ranking of training arms. The proof treats exact finite real vectors, the frozen score contribution and a fixed incoming derivative. It does not verify PyTorch, the full loss Hessian or the optimizer. The 5 numerical gradient fixtures in the parent study are a separate implementation check.

## Audit

Earlier work in xradial-scale-v1, xradial-factor-v1 and xradial-route-v1 considered individual score derivatives, rotations and recipient permutations. KeyGradient.lean sums over all incoming query contributions and analyzes the total per-key swaps and reflection used in xpiececostvector-v1. See live_formula, signal_expansion, shift_live, shift_stop, tangent_same, mirror_alternatives, factorial_interaction, penalty_split, safe_energy and reflection_negative.

Run `lake env lean -DwarningAsError=true /absolute/path/to/KeyGradient.lean` in a matching Lean 4.23.0 Mathlib project. The local run in audit.log checked all 33 theorems with warnings treated as errors. Each axiom report lists only propext, Classical.choice and Quot.sound.

# Does an early head choice predict a later role?

There are two ways to judge an early selection. Does it pick the same physical head as the final selector? Does suppressing its distant access ultimately cause more loss than suppressing the alternatives? They can disagree even when the final selector happens to pick the most consequential head.

## The three-head contrast

Fix a trained model, layer, evaluation checkpoint and report. Let $C_i$ denote the loss after suppressing distant access in head $i$ minus the clean loss. If development attention selects head $h$, its contrast is

$$
G_h=C_h-\tfrac12\sum_{j\ne h} C_j
=\tfrac32(C_h-\bar C),\qquad \bar C=(C_0+C_1+C_2)/3.
$$

The contrast measures relative cost. For example, costs $(-1,-2,-3)$ give head zero a positive contrast of 1.5 even though suppressing it improves the prediction. Adding a common offset does not affect any contrast. Multiplying the costs by a scale multiplies every contrast by that scale.

A uniform draw conditional on the cost table has expected contrast zero. A uniform draw against a fixed physical identity agrees with it one third of the time. With independent nonuniform selection probabilities $p_i,q_i$, chance agreement is $\sum_i p_i q_i$. A shared preference for low indices under ties can matter. The uniform calculation alone does not establish a statistical null for trained selectors.

## Which fits contribute?

The [experiment](../STATS.md) reads the **same final costs** for every selection time. For two choices $a,b$,

$$
G_a-G_b=\tfrac32(C_a-C_b).
$$

An unchanged choice contributes exactly zero. If every cost is between $l$ and $u$, write $R=u-l$. Then $|G_a|\le R$ and $|G_a-G_b|\le 3R/2$. Both constants are attained by costs $(1,0,0)$.

Use the same nonnegative weights summing to one across fits and reports. Let $A(a,b)$ be their weighted fraction of identical choices. Let $D(a,b)$ be the mean of $C_a-C_b$ **among mismatches**, defined as zero if there are none. The overbar below denotes the full weighted average, keeping all zero contributions.

$$
\overline G_a-\overline G_b=\tfrac32[1-A(a,b)]D(a,b).
$$

If $R$ bounds the range in every paired cell, the absolute difference cannot exceed $\tfrac32[1-A(a,b)]R$. A high agreement rate therefore limits possible divergence. It cannot determine the sign.

For the specific comparison of update 32 with initialization, write $f$ for the final selection at update 2,048. Subtract the two contrasts against $f$ to get

$$
\overline G_{32}-\overline G_0
=\tfrac32\Big([1-A(32,f)]D(32,f)-[1-A(0,f)]D(0,f)\Big).
$$

The two mismatch sets can differ. Comparing their conditional means alone changes the sample. The formula does not apply unchanged when both the selector and the evaluation checkpoint change.

## A worked reversal

Consider three equally weighted fits. In each fit, final suppression costs for its three heads are 10, 9 and 0 millinats per target. The final attention rule selects head 0. The choices below are illustrative, with indices local to each fit.

| Selection time | Choices across fits | Agreement with final | Mean cost difference on misses | Mean contrast |
|---|---|---:|---:|---:|
| Initialization | 0, 0, 2 | 2/3 | −10 | 0.5 |
| Update 32 | 0, 1, 1 | 1/3 | −1 | 4.5 |
| Final | 0, 0, 0 | 3/3 | No misses | 5.5 |

The early selector misses twice, but both misses are close. The initialization selector misses once and selects a head with zero cost. The early contrast improves by 4 millinats despite lower identity agreement. In real data, final selection uses recent attention mass, so it need not coincide with the highest suppression cost.

## Verification and scope

[Selection.lean](Selection.lean) checks the identities, bounds and counterexample in exact arithmetic. The results are deterministic statements about paired tables. They do not prove that early attention causes later sensitivity, that different fits share head semantics or that the registered thresholds pass. Run `sh proof.sh` with Lean 4.23.0 and matching Mathlib on the Lean path. The [axiom audit](audit.log) covers all 17 theorems with warnings treated as errors.

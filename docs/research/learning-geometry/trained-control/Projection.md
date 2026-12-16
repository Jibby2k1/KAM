# Holding three corners fixed can exaggerate the cost of additivity

A decoder assigns scores using the older and newer halves of a history. Imagine it gives one candidate a bonus of 4 only when **both** halves take their first value. Can we approximate this pattern by adding a score for the older half to a score for the newer one?

![Three ways to approximate a four-point score table. Reconstructing one corner pays 16 squared units, averaging diagonal references pays 8 and fitting the additive table optimally pays 4.](corners.svg)

For this example, keep the three zeros fixed and reconstruct the fourth corner. The missing value must be zero, so we pay 16 in squared error. If all four values can move, the best additive table is (3, 1, 1, −1). Each entry misses by one. The total is only 4. A fitted model can redistribute error.

## What the equations establish

Fix the latest symbol, its position and one real score. Vary the two earlier halves over two choices each. Write the four scores in row order as z = (a,b,c,d). For classification one useful score is a log odds between two fixed classes. The mixed contrast D = a − b − c + d vanishes precisely when the score is a row term plus a column term.

The alternating vector (1,−1,−1,1) is perpendicular to every additive table, and its squared length is four. Subtract D/4 times this vector from z to obtain P. For **every** additive table y the squared error splits exactly as

    ‖z − y‖² = D² / 4 + ‖P − y‖².

This proves P uniquely minimizes the equally weighted sum of squared errors. The same statement holds for averages after dividing both terms by four.

### What if we average many spliced histories?

Use the same distribution of paired reference histories w at each cell. A reference (i,j) predicts the score at (r,c) by adding the scores at (r,j) and (i,c) and subtracting the score at (i,j). Let B be the weighted mean over references. Each anchor leaves three cells intact and makes an error only at the opposite corner. Hence

    z − B = D · (w₁₁, −w₁₀, −w₀₁, w₀₀)
    ‖z − B‖² = 4 · (sum of squared reference weights) · ‖z − P‖².

For nonzero D the following factors are exact.

| Reference distribution | Squared error relative to optimum |
|---|---:|
| One corner | 4× |
| Equal mass on two diagonal corners | 2× |
| Uniform over all four corners | 1× |

Repeating the same diagonal anchors leaves the factor at two, even if each half separately looks balanced. There is an important qualification. With balanced half-marginals, w = (u, ½−u, ½−u, u), the entire excess comes from shifting every entry of P by the same (¼−u)D. A fitted offset for this table can absorb it. An offset shared over many latest symbols and positions may have to compromise.

### More common histories deserve different treatment

For strictly positive cell weights v, let H = Σᵢ 1/vᵢ. The ideal signed residual in cell i is ±D/(vᵢ H), alternating as above. The minimum weighted sum of squares is D²/H. For any additive rival, its excess is exactly the weighted squared distance to that optimum. Thus the optimum can move a rare cell further to preserve the scores of common cells. This formula requires all four weights to be positive.

## How far this result goes

The result supplies a geometric reason to run a trained control. The [motion study](../trained-control/README.md) scored real next-symbol log loss on far more than four histories and used reference banks drawn from separate participants. Its trained split decoder also shares weights across many tables. It need not achieve a least-squares projection. No numerical factor here predicts its performance, explains the size of the observed gap, or guarantees a gain from retraining. The [log-loss identity](Theory.md) describes a distinct question about probability and actual targets.

## Verification

[Lean source](Additive.lean) · [Axioms](projection-proof.log) · [Independent exact arithmetic check](check.py). The check evaluates the spliced scores from direct row and column lookups, including all four anchors, over 1,024 rational examples. It tests both uniform and unequal cell weights. Run `python3 check.py` and `lean -DwarningAsError=true Additive.lean` with Lean and Mathlib 4.23.0.

All 16 results compiled with warnings treated as errors. Every printed dependency list contains only propext, Classical.choice and Quot.sound. [Compiler record](projection-run.log) · [Exact arithmetic audit](check.log).

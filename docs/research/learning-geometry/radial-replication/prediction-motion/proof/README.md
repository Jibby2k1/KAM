# What changed in the next-token distribution?

At one fixed prefix, the network emits one logit for each possible token. A large parameter step can move these numbers substantially without changing the predicted probabilities. Adding the same number to every logit is the simplest example. Even after removing the shared shift, motion on very unlikely tokens may matter little. The exact weights below show which token movements count.

This note matches [the fixed-prefix geometry calculation](../STATS.md). It uses untempered softmax, a finite nonempty vocabulary and natural logarithms. No next-token labels enter the calculation.

## The exact finite step

Let u and v be the raw logits before and after one step. Write p and q for their softmax probabilities, d = v − u and δ = log Z(v) − log Z(u), where Z sums exponentials. Let F = KL(p‖q), R = KL(q‖p), and S = (F + R)/2. The stored field `jeffreys` equals **2S**.

Each log probability changes by dᵢ − δ. Probability changes sum to zero, so the partition term cancels from the sum of forward and reverse KL. In fact any constant b can be removed.

    S = ½ Σᵢ (qᵢ − pᵢ)(dᵢ − b).

Define the logarithmic mean Lᵢ = (qᵢ − pᵢ)/(log qᵢ − log pᵢ) when the probabilities differ, and Lᵢ = pᵢ at equality. Multiplying by the log probability change recovers qᵢ − pᵢ. Summation gives the exact center and cost.

    δ = Σᵢ Lᵢ dᵢ / Σᵢ Lᵢ
    S = ½ Σᵢ Lᵢ (dᵢ − δ)².

The center uses normalized weights. The last sum uses the original weights, whose mass can be less than one. Each weight lies between the smaller endpoint probability and the arithmetic mean of the two. The two reported Fisher quantities instead use half the variance of d under p and under q, respectively. These endpoint quantities and the exact chord measure need not coincide. Neither is a guarantee of lower target loss.

## How much movement is possible?

Let C² be the sum of squared logit changes after subtracting their unweighted vocabulary mean. Let r ≥ 0 be any common lower bound on every endpoint probability. Then

    r C²/2 ≤ S ≤ C²/4
    0 ≤ ½ Varₚ(d), ½ Var_q(d) ≤ C²/4.

To see the upper bound, replace the weighted center by the midpoint of the smallest and largest logit change. This can only increase the weighted squared error. Total weight is at most one, so the new error is at most one quarter of the squared range. The squared range is at most twice C². The final factor of one half gives C²/4. For the lower bound, replace all weights with r and minimize over the remaining constant shift. A tiny r makes this lower bound weak.

S is exactly zero if and only if all logits change by the same amount. For positive adaptive parameter step length s, Lean also checks S/s² ≤ (C/s)²/4. This is a per-prefix result. When aggregating prefixes or fits, average the squared normalized centered lengths for the right-hand side. Squaring the mean length would change the comparison.

## Entropy has a direction

For categorical entropy H, the signed change obeys

    H(q) − H(p) = −(q − p) · (u + v)/2 + (F − R)/2.

The last correction has absolute value at most S. This follows by expanding the two entropies and both directed KL terms. The first term captures whether probability moved toward high or low midpoint logits. A model can swap its two highest probabilities while preserving entropy. It can also become more confident in an incorrect token. Entropy alone cannot establish either stability or accuracy.

## Scope and verification

[FunctionStep.lean](FunctionStep.lean) verifies 28 statements including the two-sided bound, the equality criterion and entropy formula. The proof uses Mathlib and no archived study is imported. These are real-arithmetic identities. No statement verifies the software's floating-point implementation, the sampling of prefixes, generalization or optimization quality.

Run `sh proof.sh` with the prepared Lean and Mathlib 4.23.0 setup. The script treats warnings as errors, enumerates every theorem and checks each printed axiom list. The [audit](audit.log) accepts only propositional extensionality, classical choice and quotient soundness.

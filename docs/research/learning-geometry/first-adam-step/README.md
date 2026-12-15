# How much of a clipping change reaches the first AdamW step?

[The gradient experiment](../initial-alignment/) found a small pathway between detached blocks through their shared clipping scale. We held the first block's gradient fixed and replayed the two measured scales, using the original targets and then shifting only the upper targets. Across 96 cases the median absolute relative change was 0.3975% in the clipping factor, 0.00153% in the adaptive update vector and 0.00168% in the float32 parameter step. The last two quantities are Euclidean distances divided by the norm of the corresponding original vector. These are first-step measurements on training data.

![A narrow band of gradient magnitudes maximizes sensitivity](clip.png)

## Worked derivation

Consider one gradient of magnitude x. Start with zero moments, positive stabilizer ε, and positive clipping multipliers a ≥ b. After bias correction the first moment is the scaled gradient and the second is its square. In units of the learning rate, the adaptive magnitude is ax/(ax+ε). The common weight decay cancels when subtracting the two steps. The absolute difference is

    D(x) = (a−b) x ε / ((a x+ε)(b x+ε)).

Write u = √a and v = √b. The difference between a proposed upper bound and D factors into a square.

    (u−v)/(u+v) − D(x)
        = (u−v)(uv x−ε)² / ((u+v)(a x+ε)(b x+ε)) ≥ 0.

The bound is attained at x = ε/√(ab). Tiny gradients barely move the weights. Very large ones produce nearly the same normalized step either way. The greatest absolute sensitivity sits between these extremes.

In the median case the most sensitive coordinate reached 99.90% of its case-specific bound. The small change in the whole update can coexist with a nearly worst-case coordinate. The bound is absolute per weight in learning-rate units, while the vector change is relative to a whole-block norm. The two quantities have different denominators.

## Evidence and limits

[Four Lean theorems](FirstStep.lean) verify the real-valued difference, factorization, bound and equality case with a = u², b = v². [Axiom audit](FirstStep.log) used Lean and Mathlib 4.23.0 with warnings fatal. The proof concerns a scalar expression. It assumes first-step bias correction, and does not verify optimizer source code, later moments, or floating-point arithmetic.

[Measurements](clip.csv) use 16 paired starts, two architectures and three auxiliary initializations. Every reconstructed first-block gradient matched its archived byte digest. AdamW used β₁ = 0.9, β₂ = 0.95, ε = 10⁻⁸, decay 0.01 and learning rate 0.002/32. Every float64 parameter after one optimizer step agreed with the analytic expression within 10⁻¹⁴ absolute tolerance. The FP32 column includes decay and rounding. The clip factors come from the concatenated gradient norm in the original diagnostic. This is a controlled replay of those factors. No prediction gain, later-step stability or model-wide bound follows.

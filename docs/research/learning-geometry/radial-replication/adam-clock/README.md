# What does resetting Adam's step counter actually change?

Keep the model, the two moment estimates and the next clipped gradient identical. Change only the counter that Adam uses to correct its estimates. In real arithmetic, **resetting the counter from 512 to zero makes the first nonzero adaptive update more than 2.236067 times as long and less than 10 times as long**. This holds for zeroed or retained moments, with each comparison made at the same moments. The interval is a bound. It does not predict the actual multiplier.

There is a subtle reversal. With identical moments at a later comparison, the younger counter can **reduce** the update. At step 32 versus 544 one example gives less than 94% of the older magnitude. From step 128 on, the counter alone changes a matched update by less than 0.071%. Any persistent effect of the initial reset could therefore involve the distinct states produced by earlier updates. The proof cannot tell us how far two trained models drift apart.

## Three certified comparisons

| Younger step | Older step | Ratio of younger to older adaptive magnitude |
|---|---|---|
| 1 | 513 | Strictly between 2.236067 and 10 for every shared state with positive denominator norm |
| 32 | 544 | Less than 0.94 in a scalar example with η · abs(m) = √v = 1 and ε = 10⁻⁸ |
| n ≥ 128 | n + d, d ≥ 0 | Strictly between 0.99929 and 1.000002 at every shared state with positive denominator norm |

Numbers denote the step **used** for the update. Resetting the optimizer slot to zero means that the next step uses 1. Each pair of columns compares two evaluations of a single post-gradient state. After the first update two freely trained models may have different gradients, parameters and moments. The later bounds apply only when those states are matched for the comparison.

## Where the numbers come from

Write a and b for the two exponential averaging coefficients. With stored first and second moments m₀ and v₀ and the same clipped gradient g, the raw new moments are

    m = a m₀ + (1 − a) g
    v = b v₀ + (1 − b) g².

Take v₀ ≥ 0, so v ≥ 0. For each coordinate set x = η abs(m), u = √v, P = 1 − aⁿ and r = √(1 − bⁿ). Assume η ≥ 0, 0 ≤ a,b < 1, n ≥ 1 and ε > 0. The adaptive magnitude at step n is

    U(n) = x / [P (u/r + ε)].

For step n+d let Q = 1 − aⁿ⁺ᵈ and s = √(1 − bⁿ⁺ᵈ). Then 0 < r ≤ s and

    U(n) = F U(n+d)
    F = (Q/P) (u/s + ε)/(u/r + ε)
    (Q/P) (r/s) ≤ F ≤ Q/P.

The fraction in F is a weighted average of r/s and 1, with respective weights u/r and ε. A coordinate dominated by ε can react more strongly to the reset. When ε = 0 and u > 0 the lower expression is exact. The zero-epsilon lemma excludes u = 0, where the ordinary formula is undefined.

The multiplicative inequalities also hold when x vanishes. Squaring, summing over a finite set of coordinates and taking the square root preserves the same bounds on Euclidean lengths. Divide only when the older length is positive. For valid Adam states use nonnegative second moments. Lean's real square root is total, so the general algebraic lemmas also accept inputs outside the intended optimizer domain.

For every nonnegative d, the ratio of positive-denominator lengths lies between √(1 − bⁿ) and 1/(1 − aⁿ). Both endpoints tend to one as n grows. This squeeze works even if the offset d and the common moments change with n. It does not apply to holding the younger step at one while increasing only the older step.

The numerical theorems use a = 0.9 and b = 0.95 with exact rational comparisons. The study specialization fixes ε = 0.00000001 and η = 0.000601884765625. The example at step 32 normalizes the numerator to one since both magnitudes scale with the same positive numerator. Its post-moment values are a mathematical example, with no empirical frequency or trajectory claim.

## Limits and verification

The bound covers the adaptive term alone. In AdamW the actual displacement also includes decoupled weight decay. Adding the same signed contribution to both updates can reverse a magnitude comparison. For example, magnitudes 3 and 1 become 0 and 2 after adding −3 to positive updates. The proof includes this counterexample. Finite precision rounding, the optimizer implementation, data order, physical hardware and held scores are outside the verified model.

[Clock.lean](Clock.lean) contains the scalar identity, finite-vector extension, limit and concrete theorems. The most direct entries are `study_first_step`, `later_ratio`, `ratio_limit`, `attenuation_at_32` and `common_shift_counterexample`. The 19 statements were checked using Lean 4.23.0 and Mathlib v4.23.0 with warnings treated as errors. Every theorem reported only propext, Classical.choice and Quot.sound in the [audit](audit.log).

![The step ratio for a 512-step offset](clock.png)

Run `sh proof.sh` in a Lean 4.23.0 environment with Mathlib v4.23.0 built and LEAN_PATH set. The script checks the compiler version and each theorem’s axioms.

# How much can one eighth of a count model help?

A probability mixture assigns a fixed fraction of each forecast to a second model. It can protect against a large loss while still allowing a large gain when the first model barely considered the right answer.

## One prediction

Let m be the total probability the base model assigns to eligible IDs, those absent from the prefix. Within that set, let p and q be the base and count probabilities of the actual target. Assume m and p are positive and q is nonnegative. For weight t between zero and one, keep familiar probabilities fixed and replace the eligible target's probability mp with m((1−t)p + tq). The mass m cancels in the ratio. The log loss saved is

    g(t, r) = log(1 + t(r − 1)),    r = q/p.

Assign r = 1 to familiar targets so they contribute zero to both the saving and the ratio excess. The count model uses the last ID to choose its row. Renormalizing that row over eligible IDs still uses the prefix, as does the base distribution.

For 0 < t < 1, improvement requires r > 1 and occurs whenever that holds. At t = 1/8:

* The worst possible loss increase is log(8/7), about 0.13353 nats per eligible prediction. Smoothing that makes q strictly positive keeps each loss increase below that bound.
* If q is twice p, the saving is log(9/8), about 0.11778 nats. If q is nine times p, the mixed forecast doubles the original probability, saving log 2.
* Saving more than u nats requires and suffices that r > 8 exp(u) − 7. This is a probability interpolation. A weighted average of log scores has a different gain.

## Many predictions

For any fixed finite panel, write A = Σ(rᵢ − 1) and B = Σ(rᵢ − 1)², including familiar targets as above. The total saving G(t) obeys

    G(t) ≤ tA                  for 0 ≤ t < 1,
    G(t) ≥ tA − 2t²B           for 0 ≤ t ≤ 1/2.

The upper bound follows from log x ≤ x − 1. Applying the same inequality to 1/x gives log x ≥ 1 − 1/x. When x ≥ 1/2, this is at least (x − 1) − 2(x − 1)². Summing proves the lower bound.

Consequently **some common positive weight below one improves total log score exactly when A > 0**. For positive A, one witness is min(1/2, A/(4(B+1))). This is an existence proof on the specified observations. Computing the witness on a test panel would use its labels.

The fixed one-eighth choice has its own test. For example, two equally weighted ratios 0.1 and 2 give positive A but mixed probability ratios 0.8875 and 1.125. Their product is 0.9984375, so total log score falls slightly. The arithmetic mean ratio alone cannot justify a given weight. In general, the weighted mean log saving is bounded above by the log saving evaluated at the weighted mean ratio, by concavity.

## Verification

[Blend.lean](Blend.lean) verifies 15 results including mass cancellation, familiar-target neutrality, the downside floor, strict sign and threshold tests, the total bounds, the existence equivalence and the weighted inequality. Assumptions concern real arithmetic on a fixed collection of ratios. The proofs do not certify the implementation of the count law, observed exposure, generalization, statistical inference or optimality of the fixed weight. The illustrative numerical values are rounded separately.

Run `sh blend.sh` with Lean 4.23.0 and Mathlib v4.23.0 configured. Warnings are errors. The [audit](blend.log) checks each declaration in order for only propext, Classical.choice and Quot.sound.

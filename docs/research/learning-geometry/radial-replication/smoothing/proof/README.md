# When can a teaching signal change the order of words?

Suppose a context has two plausible continuations. The real probabilities favor one by two percentage points. Mixing in 10% uniform advice shrinks the gap to 1.8 points. Both words receive exactly the same contribution from the teacher, so the favorite stays ahead. Even a teacher that favors the other word by 15 points cannot reverse this pair. A teacher advantage of exactly 18 points produces a tie. Above 18 points the other word takes the lead.

## Population optimum

At a fixed context let p be the true next-token distribution, t the teacher distribution and a the teacher weight. A randomized teacher can be represented by its conditional mean. The weighted expected log loss equals the cross entropy with target

**m = (1 − a)p + a t.**

For a finite vocabulary, positive teacher probabilities and 0 < a ≤ 1, the unique minimizing probability distribution among strictly positive forecasts is m. The proof uses the tangent inequality for the logarithm, following the earlier EntropyGap calculation. Uniqueness is in probability space. Many parameter settings could represent the same distribution.

## Exact boundary and ties

Let d = p(i) − p(j) and g = t(j) − t(i). The new gap is (1 − a)d − ag. For uniform advice g vanishes for every pair. With a < 1, all ranks and ties are unchanged, including the convention of resolving ties in favor of the smaller token ID.

At a = 0.1 the teacher moves j strictly above i exactly when g > 9d. At g = 9d, j leads only if its ID is smaller. If p was tied, any positive teacher weight makes the teacher’s preference decisive. Because g cannot exceed one, a native gap above 1/9 is protected against every teacher at this weight.

## A bound for finite fits

Suppose a fitted predictor q differs from m by at most e on each of the two tokens. If the ideal gap exceeds 2e, the fit preserves the order. Conversely, if p favors i by d > 0 but q gives j at least as much probability under 10% uniform smoothing, at least one of the two probabilities differs from m by at least 0.45d.

The true p is unknown for natural text. The observed label at a single position cannot measure this gap. Comparing two trained predictors cannot by itself establish which is closer to p. Both finite fitting error and the change to ordinary targets during the second pass can affect empirical ranks. These theorems establish neither convergence nor a prediction about the direction of the final empirical effect.

[Lean source](Smoothing.lean) · [Compiler and axiom audit](audit.log)

Run Lean 4.23.0 with Mathlib v4.23.0 using `lake env lean -DwarningAsError=true Smoothing.lean`. All 15 theorems print their axiom dependencies. Only propext, Classical.choice and Quot.sound occur.

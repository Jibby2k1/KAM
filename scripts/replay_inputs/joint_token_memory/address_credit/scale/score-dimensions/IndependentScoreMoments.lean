import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

open scoped BigOperators

namespace IndependentScoreMoments

/-- One entry-product term in the score-error square factorizes under independent query/key draws. -/
theorem independent_entry_product {Q K : Type*}
    (queries : Finset Q) (keys : Finset K)
    (wq : Q → ℝ) (wk : K → ℝ)
    (qa qb : Q → ℝ) (ka kb : K → ℝ) :
    (∑ q ∈ queries, ∑ k ∈ keys, wq q * wk k * (qa q * ka k) * (qb q * kb k)) =
      (∑ q ∈ queries, wq q * qa q * qb q) * (∑ k ∈ keys, wk k * ka k * kb k) := by
  rw [Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro q _
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro k _
  ring

/-- Reversing a strict score pair requires squared error at least half its original gap squared. -/
theorem squared_error_of_rank_reversal (high low errorHigh errorLow : ℝ)
    (strict : low < high) (reversal : high + errorHigh ≤ low + errorLow) :
    (high - low)^2 / 2 ≤ errorHigh^2 + errorLow^2 := by
  have gap : 0 ≤ high - low := by linarith
  have needed : high - low ≤ errorLow - errorHigh := by linarith
  have squared : (high - low)^2 ≤ (errorLow - errorHigh)^2 := by
    nlinarith [mul_nonneg (sub_nonneg.mpr needed)
      (show 0 ≤ errorLow - errorHigh + (high - low) by linarith)]
  nlinarith [sq_nonneg (errorLow + errorHigh)]

/-- Opposite half-gap changes attain the tie at the minimum cost. -/
theorem half_gap_ties (high low : ℝ) :
    high - (high - low)/2 = low + (high - low)/2 ∧
      (-(high - low)/2)^2 + ((high - low)/2)^2 = (high - low)^2/2 := by
  constructor <;> ring

/-- Unnormalized squared loss of l rᵀ against the identity score on all four pairs. -/
def independentLoss (l₀ l₁ r₀ r₁ : ℝ) : ℝ :=
    (1-l₀*r₀)^2 + (l₀*r₁)^2 + (l₁*r₀)^2 + (1-l₁*r₁)^2

/-- Unnormalized squared loss on the two pairs with matching query and key indices. -/
def matchedLoss (l₀ l₁ r₀ r₁ : ℝ) : ℝ :=
    (1-l₀*r₀)^2 + (1-l₁*r₁)^2

/-- The other coupling of uniform query and key marginals uses the crossed index pairs. -/
def crossedLoss (l₀ l₁ r₀ r₁ : ℝ) : ℝ :=
    (l₀*r₁)^2 + (l₁*r₀)^2

/-- Any rank-one factorization has independent loss at least one, by an exact sum of squares. -/
theorem independent_rank_one_lower (l₀ l₁ r₀ r₁ : ℝ) :
    1 ≤ independentLoss l₀ l₁ r₀ r₁ := by
  have identity :
      independentLoss l₀ l₁ r₀ r₁ =
        1 + (1-l₀*r₀-l₁*r₁)^2 + (l₀*r₁-l₁*r₀)^2 := by
    unfold independentLoss
    ring
  rw [identity]
  nlinarith [sq_nonneg (1-l₀*r₀-l₁*r₁), sq_nonneg (l₀*r₁-l₁*r₀)]

/-- A minimizer of the independent objective fails to minimize the matched-pair objective,
    while the exact matched-pair fit fails on a different coupling with the same marginals. -/
theorem same_marginals_different_pairing :
    independentLoss 1 0 1 0 = 1 ∧ matchedLoss 1 0 1 0 = 1 ∧
    matchedLoss 1 1 1 1 = 0 ∧ crossedLoss 1 1 1 1 = 2 ∧
    crossedLoss 1 0 1 0 = 0 := by
  norm_num [independentLoss, matchedLoss, crossedLoss]

#print axioms independent_entry_product
#print axioms squared_error_of_rank_reversal
#print axioms half_gap_ties
#print axioms independent_rank_one_lower
#print axioms same_marginals_different_pairing

end IndependentScoreMoments

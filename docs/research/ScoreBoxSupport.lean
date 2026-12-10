import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.Order.BigOperators.Group.Finset

open scoped BigOperators

namespace ScoreBoxSupport

/-- In the signed excess over a threshold, each weight may be maximized
independently. The maximizing endpoints form a prefix in payoff order. -/
theorem signed_excess_le_threshold_corner {ι : Type*} (indices : Finset ι)
    (x lo hi w : ι → ℝ) (r : ℝ)
    (lower : ∀ i ∈ indices, lo i ≤ w i)
    (upper : ∀ i ∈ indices, w i ≤ hi i) :
    (∑ i ∈ indices, w i * (x i - r)) ≤
      ∑ i ∈ indices, (if r ≤ x i then hi i else lo i) * (x i - r) := by
  apply Finset.sum_le_sum
  intro i member
  by_cases sign : r ≤ x i
  · rw [if_pos sign]
    exact mul_le_mul_of_nonneg_right (upper i member) (sub_nonneg.mpr sign)
  · rw [if_neg sign]
    exact mul_le_mul_of_nonpos_right (lower i member) (sub_nonpos.mpr (le_of_not_ge sign))

/-- A nonpositive signed excess at the threshold corner certifies an
upper bound on the normalized write for all positive-total box weights. -/
theorem normalized_write_le_threshold {ι : Type*} (indices : Finset ι)
    (x lo hi w : ι → ℝ) (r : ℝ)
    (lower : ∀ i ∈ indices, lo i ≤ w i)
    (upper : ∀ i ∈ indices, w i ≤ hi i)
    (positive : 0 < ∑ i ∈ indices, w i)
    (corner : (∑ i ∈ indices, (if r ≤ x i then hi i else lo i) * (x i - r)) ≤ 0) :
    (∑ i ∈ indices, w i * x i) / (∑ i ∈ indices, w i) ≤ r := by
  have excess := (signed_excess_le_threshold_corner indices x lo hi w r lower upper).trans corner
  simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul] at excess
  exact (div_le_iff₀ positive).2 (by
    rw [mul_comm r]
    exact sub_nonpos.mp excess)

end ScoreBoxSupport

#print axioms ScoreBoxSupport.signed_excess_le_threshold_corner
#print axioms ScoreBoxSupport.normalized_write_le_threshold

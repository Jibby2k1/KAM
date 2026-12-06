import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace WidthLogGeometry

def mix {ι : Type*} (a : ℝ) (p q : ι → ℝ) (i : ι) : ℝ :=
  (1 - a) * p i + a * q i

/-- If the true law is exactly on the mixture segment, the expected negative
log score has zero first derivative at the matching mixture weight. The
summand is written as its finite algebraic score derivative. -/
theorem expected_score_stationary {ι : Type*} [Fintype ι]
    (a : ℝ) (p q : ι → ℝ)
    (h_sum : ∑ i, p i = ∑ i, q i)
    (h_pos : ∀ i, 0 < mix a p q i) :
    ∑ i, mix a p q i * ((p i - q i) / mix a p q i) = 0 := by
  have h (i : ι) :
      mix a p q i * ((p i - q i) / mix a p q i) = p i - q i := by
    field_simp [(h_pos i).ne']
  simp_rw [h]
  rw [Finset.sum_sub_distrib, h_sum, sub_self]

/-- The finite curvature at the true mixture weight is positive if any
coordinate differs between the two endpoints. -/
theorem positive_expected_curvature {ι : Type*} [Fintype ι]
    (a : ℝ) (p q : ι → ℝ) (h_pos : ∀ i, 0 < mix a p q i)
    (changed : ∃ i, p i ≠ q i) :
    0 < ∑ i, (p i - q i)^2 / mix a p q i := by
  obtain ⟨j, hj⟩ := changed
  apply Finset.sum_pos'
  · intro i _
    exact div_nonneg (sq_nonneg _) (h_pos i).le
  · exact ⟨j, Finset.mem_univ j, div_pos (sq_pos_of_ne_zero (sub_ne_zero.mpr hj)) (h_pos j)⟩

end WidthLogGeometry

#print axioms WidthLogGeometry.expected_score_stationary
#print axioms WidthLogGeometry.positive_expected_curvature

import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace AdaptiveBackoff

/-- Identical probabilities outside the changed support contribute zero. -/
theorem slope_restrict [DecidableEq α] (all changed : Finset α)
    (subset : changed ⊆ all) (teacher ratio : α → ℝ)
    (outside : ∀ i ∈ all, i ∉ changed → ratio i = 1) :
    ∑ i ∈ changed, teacher i * (ratio i - 1) =
      ∑ i ∈ all, teacher i * (ratio i - 1) := by
  apply Finset.sum_subset subset
  intro i hi hn
  rw [outside i hi hn, sub_self, mul_zero]

/-- Each token's log-mixture derivative is nonincreasing where valid. -/
theorem derivative_order (s a b : ℝ) (hab : a ≤ b)
    (ha : 0 < 1+a*s) (hb : 0 < 1+b*s) :
    s/(1+b*s) ≤ s/(1+a*s) := by
  apply (div_le_div_iff₀ hb ha).2
  have hx := mul_nonneg (sub_nonneg.mpr hab) (sq_nonneg s)
  nlinarith only [hx]

/-- Nonnegative teacher weights preserve the derivative order on the
    finite successor set. This justifies bracketed search for zero. -/
theorem teacher_derivative_order (ids : Finset α) (teacher slope : α → ℝ)
    (a b : ℝ) (hab : a ≤ b)
    (hn : ∀ v ∈ ids, 0 ≤ teacher v)
    (ha : ∀ v ∈ ids, 0 < 1+a*slope v)
    (hb : ∀ v ∈ ids, 0 < 1+b*slope v) :
    ∑ v ∈ ids, teacher v * (slope v/(1+b*slope v)) ≤
      ∑ v ∈ ids, teacher v * (slope v/(1+a*slope v)) := by
  apply Finset.sum_le_sum
  intro v hv
  exact mul_le_mul_of_nonneg_left (derivative_order (slope v) a b hab (ha v hv) (hb v hv)) (hn v hv)

#print axioms slope_restrict
#print axioms derivative_order
#print axioms teacher_derivative_order

end AdaptiveBackoff

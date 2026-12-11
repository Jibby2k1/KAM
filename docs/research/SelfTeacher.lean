import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace SelfTeacher

/-- Averaging an action's finite log ratio under the unchanged forecast
can never certify positive predictive utility for that action.
Both forecasts are positive and normalized on the same support. -/
theorem self_expected_change_nonpositive {ι : Type*} (s : Finset ι)
    (base revised : ι → ℝ)
    (p : ∀ i ∈ s, 0 < base i) (q : ∀ i ∈ s, 0 < revised i)
    (normalized : (∑ i ∈ s, revised i) = ∑ i ∈ s, base i) :
    (∑ i ∈ s, base i * (Real.log (revised i) - Real.log (base i))) ≤ 0 := by
  calc
    _ ≤ ∑ i ∈ s, (revised i - base i) := by
      apply Finset.sum_le_sum
      intro i hi
      rw [← Real.log_div (q i hi).ne' (p i hi).ne']
      have one := Real.log_le_sub_one_of_pos (div_pos (q i hi) (p i hi))
      have h := mul_le_mul_of_nonneg_left one (p i hi).le
      convert h using 1
      field_simp [(p i hi).ne']
    _ = 0 := by rw [Finset.sum_sub_distrib, normalized, sub_self]

end SelfTeacher

#print axioms SelfTeacher.self_expected_change_nonpositive

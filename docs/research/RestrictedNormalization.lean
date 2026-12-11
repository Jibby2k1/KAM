import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp

open scoped BigOperators

namespace RestrictedNormalization

/-- The direct restricted normalization equals conditioning the dense one in real arithmetic. -/
theorem condition_subset {I : Type*} (retained : Finset I) (weight : I → ℝ)
    (total : ℝ) (ht : total ≠ 0) (hr : (∑ j ∈ retained, weight j) ≠ 0) (i : I) :
    (weight i / total) / (∑ j ∈ retained, weight j / total) =
      weight i / (∑ j ∈ retained, weight j) := by
  have sum_condition : (∑ j ∈ retained, weight j / total) =
      (∑ j ∈ retained, weight j) / total := by
    simp only [div_eq_mul_inv, Finset.sum_mul]
  rw [sum_condition]
  field_simp

#print axioms condition_subset
end RestrictedNormalization

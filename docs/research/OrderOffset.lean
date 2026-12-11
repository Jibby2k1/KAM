import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace OrderOffset

/-- Centering decomposes squared error into centered energy and offset energy. -/
theorem centered_square {I : Type*} (s : Finset I) (x : I → ℝ) (b : ℝ)
    (hz : ∑ i ∈ s, x i = 0) :
    (∑ i ∈ s, (x i+b)^2) = (∑ i ∈ s, (x i)^2) + (s.card : ℝ)*b^2 := by
  have h : (∑ i ∈ s, (x i+b)^2) = ∑ i ∈ s, ((x i)^2 + 2*b*x i + b^2) := by
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [h, Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, hz]
  simp

/-- Pairing a lower and upper half makes the median optimal for absolute error. -/
theorem median_paired {I : Type*} (s : Finset I) (lo hi : I → ℝ) (med b : ℝ)
    (hl : ∀ i ∈ s, lo i ≤ med) (hh : ∀ i ∈ s, med ≤ hi i) :
    (∑ i ∈ s, (|med-lo i|+|hi i-med|)) ≤ ∑ i ∈ s, (|b-lo i|+|hi i-b|) := by
  apply Finset.sum_le_sum
  intro i hm
  rw [abs_of_nonneg (sub_nonneg.mpr (hl i hm)), abs_of_nonneg (sub_nonneg.mpr (hh i hm))]
  have e : med-lo i+(hi i-med) = (b-lo i)+(hi i-b) := by ring
  rw [e]
  have hx : (b-lo i)+(hi i-b) ≤ |(b-lo i)+(hi i-b)| := le_abs_self _
  exact hx.trans (abs_add_le (b-lo i) (hi i-b))

#print axioms centered_square
#print axioms median_paired
end OrderOffset

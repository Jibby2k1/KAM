import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace TeacherMargin

variable {ι : Type*}

noncomputable def expectedGain (s : Finset ι) (p payoff : ι → ℝ) : ℝ :=
  ∑ i ∈ s, p i * payoff i

/-- In the routing application, payoff is the finite log-probability
ratio of the two actions. Equal total probability permits centering
this payoff at any constant without changing the teacher error. -/
theorem centered_mismatch (s : Finset ι) (truth teacher payoff : ι → ℝ)
    (center : ℝ) (normalized : (∑ i ∈ s, truth i) = ∑ i ∈ s, teacher i) :
    expectedGain s truth payoff - expectedGain s teacher payoff =
      ∑ i ∈ s, (truth i - teacher i) * (payoff i - center) := by
  unfold expectedGain
  have centered : (∑ i ∈ s, (truth i - teacher i) * center) = 0 := by
    rw [← Finset.sum_mul, Finset.sum_sub_distrib, normalized, sub_self, zero_mul]
  calc
    _ = ∑ i ∈ s, (truth i - teacher i) * payoff i := by
      rw [← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ = (∑ i ∈ s, (truth i - teacher i) * payoff i) -
        ∑ i ∈ s, (truth i - teacher i) * center := by rw [centered, sub_zero]
    _ = _ := by
      rw [← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl
      intro i _
      ring

/-- Uniform control on the centered payoff converts total variation
control on the teacher into an exact finite-action credit bound. -/
theorem finite_credit_bound (s : Finset ι) (truth teacher payoff : ι → ℝ) (center radius : ℝ)
    (normalized : (∑ i ∈ s, truth i) = ∑ i ∈ s, teacher i)
    (bounded : ∀ i ∈ s, |payoff i - center| ≤ radius) :
    |expectedGain s truth payoff - expectedGain s teacher payoff| ≤
      radius * ∑ i ∈ s, |truth i - teacher i| := by
  rw [centered_mismatch s truth teacher payoff center normalized]
  calc
    _ ≤ ∑ i ∈ s, |(truth i - teacher i) * (payoff i - center)| :=
      Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i ∈ s, |truth i - teacher i| * radius := by
      apply Finset.sum_le_sum
      intro i hi
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (bounded i hi) (abs_nonneg _)
    _ = _ := by rw [← Finset.sum_mul, mul_comm]

end TeacherMargin

#print axioms TeacherMargin.centered_mismatch
#print axioms TeacherMargin.finite_credit_bound

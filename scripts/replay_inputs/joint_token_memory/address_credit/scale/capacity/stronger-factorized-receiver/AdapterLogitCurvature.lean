import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace AdapterLogitCurvature

/-- Exponentiating centered logit changes has mean at least one under
a normalized native token distribution. -/
theorem exp_centered_ge_one {ι : Type*} (s : Finset ι) (p d : ι → ℝ)
    (hpos : ∀ i ∈ s, 0 ≤ p i) (hnorm : ∑ i ∈ s, p i = 1) :
    1 ≤ ∑ i ∈ s, p i * Real.exp (d i - ∑ j ∈ s, p j * d j) := by
  let μ := ∑ j ∈ s, p j * d j
  have h : ∑ i ∈ s, p i * (1 + (d i - μ)) ≤
      ∑ i ∈ s, p i * Real.exp (d i - μ) := by
    apply Finset.sum_le_sum
    intro i hi
    have one : 1 + (d i - μ) ≤ Real.exp (d i - μ) := by
      simpa only [add_comm] using Real.add_one_le_exp (d i - μ)
    exact mul_le_mul_of_nonneg_left one (hpos i hi)
  have a : ∑ i ∈ s, p i * (1 + (d i - μ)) = 1 := by
    simp only [mul_add, mul_one, mul_sub, Finset.sum_add_distrib, Finset.sum_sub_distrib]
    rw [← Finset.sum_mul, hnorm, one_mul]
    change 1 + (μ - μ) = 1
    ring
  rw [← a]
  exact h

/-- The excess over the signed linear contribution to the log loss
is nonnegative. -/
theorem remainder_nonnegative {ι : Type*} (s : Finset ι) (p d : ι → ℝ)
    (hpos : ∀ i ∈ s, 0 ≤ p i) (hnorm : ∑ i ∈ s, p i = 1) :
    0 ≤ Real.log (∑ i ∈ s, p i * Real.exp (d i - ∑ j ∈ s, p j * d j)) := by
  exact Real.log_nonneg (exp_centered_ge_one s p d hpos hnorm)

theorem remainder_constant {ι : Type*} (s : Finset ι) (p : ι → ℝ) (d : ℝ)
    (hnorm : ∑ i ∈ s, p i = 1) :
    Real.log (∑ i ∈ s, p i * Real.exp (d - ∑ j ∈ s, p j * d)) = 0 := by
  have sum_shift : ∑ j ∈ s, p j * d = d := by
    rw [← Finset.sum_mul, hnorm, one_mul]
  simp only [sum_shift, sub_self, Real.exp_zero, mul_one, hnorm, Real.log_one]

/-- Writing the shift in target log loss as its signed first-order
component plus the centered log-partition remainder. -/
theorem loss_change_split {ι : Type*} (s : Finset ι) (p d : ι → ℝ) (y : ι)
    (positive : 0 < ∑ i ∈ s, p i * Real.exp (d i)) :
    Real.log (∑ i ∈ s, p i * Real.exp (d i)) - d y =
      (∑ i ∈ s, p i * d i) - d y +
      Real.log (∑ i ∈ s, p i * Real.exp (d i - ∑ j ∈ s, p j * d j)) := by
  let m := ∑ i ∈ s, p i * d i
  have e : (∑ i ∈ s, p i * Real.exp (d i - m)) =
      (∑ i ∈ s, p i * Real.exp (d i)) / Real.exp m := by
    simp only [Real.exp_sub, div_eq_mul_inv, ← mul_assoc, ← Finset.sum_mul]
  change _ = m - d y + Real.log (∑ i ∈ s, p i * Real.exp (d i - m))
  rw [e, Real.log_div positive.ne' (Real.exp_pos m).ne', Real.log_exp]
  ring

#print axioms exp_centered_ge_one
#print axioms remainder_nonnegative
#print axioms remainder_constant
#print axioms loss_change_split

end AdapterLogitCurvature

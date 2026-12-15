import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring
open Finset
namespace Sensitivity
variable {I D : Type} [Fintype I] [Fintype D]
def mean (p z : I → ℝ) := ∑ i, p i * z i
def variance (p z : I → ℝ) := ∑ i, p i * (z i - mean p z)^2

theorem moment (p z : I → ℝ) (hp : ∑ i, p i = 1) :
    variance p z = (∑ i, p i * z i ^ 2) - (mean p z)^2 := by
  have e : ∀ i, p i * (z i - mean p z)^2 =
      p i * z i ^ 2 - p i * z i * (2 * mean p z) + p i * (mean p z)^2 := by
    intro i
    ring
  unfold variance
  simp_rw [e, sum_add_distrib, sum_sub_distrib, ← sum_mul, hp]
  unfold mean
  ring

theorem offset (p z : I → ℝ) (c : ℝ) (hp : ∑ i, p i = 1) :
    variance p (fun i => z i + c) = variance p z := by
  have e : mean p (fun i => z i+c) = mean p z + c := by
    unfold mean
    simp_rw [mul_add, sum_add_distrib, ← sum_mul, hp, one_mul]
  unfold variance
  rw [e]
  simp

theorem scale (p z : I → ℝ) (c : ℝ) :
    variance p (fun i => c * z i) = c^2 * variance p z := by
  have e : mean p (fun i => c*z i) = c * mean p z := by
    unfold mean
    rw [mul_sum]
    apply sum_congr rfl
    intro i _
    ring
  unfold variance
  rw [e, mul_sum]
  apply sum_congr rfl
  intro i _
  ring

theorem axes (p : I → ℝ) (k : I → D → ℝ) (c : ℝ) (hp : ∑ i, p i = 1) :
    (∑ d, variance p (fun i => c * k i d)) =
    c^2 * ((∑ i, p i * ∑ d, k i d ^ 2) - ∑ d, (mean p (fun i => k i d))^2) := by
  simp_rw [scale, moment p _ hp, ← mul_sum, sum_sub_distrib]
  rw [sum_comm (f := fun d i => p i * k i d ^ 2)]
  simp_rw [mul_sum]
end Sensitivity
#print axioms Sensitivity.moment
#print axioms Sensitivity.offset
#print axioms Sensitivity.scale
#print axioms Sensitivity.axes

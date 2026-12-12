import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
open Finset
namespace Position
variable {ι : Type} [Fintype ι]

theorem point (x y : ℝ) : 2 * min x y = x + y - |x-y| := by
  rcases le_total x y with h | h
  · rw [min_eq_left h, abs_of_nonpos (sub_nonpos.mpr h)]
    ring
  · rw [min_eq_right h, abs_of_nonneg (sub_nonneg.mpr h)]
    ring

theorem lostBudget (x y : ι → ℝ) :
    2 * (min (∑ i, x i) (∑ i, y i) - ∑ i, min (x i) (y i)) =
      (∑ i, |x i - y i|) - |∑ i, (x i - y i)| := by
  rw [mul_sub, point, mul_sum]
  simp_rw [point (x _) (y _)]
  rw [sum_sub_distrib, sum_add_distrib, sum_sub_distrib]
  ring

theorem center (a b w : ι → ℝ) (c : ℝ) (mass : ∑ i, a i = ∑ i, b i) :
    (∑ i, w i * (a i - b i)) = ∑ i, (w i - c) * (a i - b i) := by
  simp_rw [sub_mul]
  rw [sum_sub_distrib, ← mul_sum, sum_sub_distrib, mass, sub_self, mul_zero, sub_zero]

theorem sensitivity (a b w : ι → ℝ) (c r : ℝ) (mass : ∑ i, a i = ∑ i, b i)
    (spread : ∀ i, |w i - c| ≤ r) :
    |∑ i, w i * (a i - b i)| ≤ r * ∑ i, |a i - b i| := by
  rw [center a b w c mass, mul_sum]
  apply le_trans (abs_sum_le_sum_abs _ _)
  apply sum_le_sum
  intro i _
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_right (spread i) (abs_nonneg _)
end Position
#print axioms Position.lostBudget
#print axioms Position.center
#print axioms Position.sensitivity
#print axioms Position.point

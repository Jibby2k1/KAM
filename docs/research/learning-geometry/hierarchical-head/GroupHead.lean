import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
namespace GroupHead
open Finset
variable {ι : Type} [Fintype ι]

-- In one block the target logit and every competitor move together.
theorem odds (a b d β : ℝ) :
    Real.exp (β*(a+d)) / Real.exp (β*(b+d)) =
    Real.exp (β*a) / Real.exp (β*b) := by
  rw [← Real.exp_sub, ← Real.exp_sub]
  congr 1
  ring

theorem mass (z : ι → ℝ) (d β : ℝ) :
    ∑ i, Real.exp (β*(z i+d)) = Real.exp (β*d) * ∑ i, Real.exp (β*z i) := by
  rw [mul_sum]
  apply sum_congr rfl
  intro i _
  rw [← Real.exp_add]
  congr 1
  ring

theorem conditional (z : ι → ℝ) (d β : ℝ) (i : ι) :
    Real.exp (β*(z i+d)) / (∑ j, Real.exp (β*(z j+d))) =
    Real.exp (β*z i) / (∑ j, Real.exp (β*z j)) := by
  rw [mass, mul_add, Real.exp_add, mul_comm (Real.exp (β*z i))]
  exact mul_div_mul_left _ _ (Real.exp_ne_zero _)

-- Centering assumption is the definition of a block mean.
theorem split (x : ι → ℝ) (m d : ℝ) (h : ∑ i, (x i-m) = 0) :
    ∑ i, (x i-d)^2 = (∑ i, (x i-m)^2) + ∑ _i : ι, (m-d)^2 := by
  calc
    _ = ∑ i, ((x i-m)^2 + (m-d)^2 + (2*(m-d))*(x i-m)) := by
      apply sum_congr rfl
      intro i _
      ring
    _ = _ := by rw [sum_add_distrib, sum_add_distrib, ← mul_sum, h, mul_zero, add_zero]

theorem best (x : ι → ℝ) (m d : ℝ) (h : ∑ i, (x i-m) = 0) :
    ∑ i, (x i-m)^2 ≤ ∑ i, (x i-d)^2 := by
  rw [split x m d h]
  exact le_add_of_nonneg_right (sum_nonneg fun _ _ => sq_nonneg _)
end GroupHead
#print axioms GroupHead.odds
#print axioms GroupHead.mass
#print axioms GroupHead.conditional
#print axioms GroupHead.split
#print axioms GroupHead.best

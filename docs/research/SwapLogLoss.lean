import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace SwapLogLoss

/-- A scorer using swap-invariant information assigns the same probability
    to the same candidate in the two opposite-label worlds. -/
theorem balanced_swap_loss (p : ℝ) (hp : 0 < p) (h₁ : p < 1) :
    Real.log 2 ≤ (-Real.log p - Real.log (1-p))/2 := by
  have hcomp : 0 < 1-p := sub_pos.mpr h₁
  have hprod : 0 < p*(1-p) := mul_pos hp hcomp
  have hbound : p*(1-p) ≤ (1/2 : ℝ)*(1/2) := by
    nlinarith [sq_nonneg (p-1/2)]
  have hlog := Real.log_le_log hprod hbound
  rw [Real.log_mul hp.ne' hcomp.ne', Real.log_mul (by norm_num : (1/2 : ℝ) ≠ 0)
      (by norm_num : (1/2 : ℝ) ≠ 0)] at hlog
  have hhalf : Real.log (1/2 : ℝ) = -Real.log 2 := by
    rw [one_div, Real.log_inv]
  rw [hhalf] at hlog
  linarith

theorem balanced_swap_loss_attained :
    (-Real.log (1/2 : ℝ) - Real.log (1-(1/2 : ℝ)))/2 = Real.log 2 := by
  have hhalf : Real.log (1/2 : ℝ) = -Real.log 2 := by
    rw [one_div, Real.log_inv]
  have hcomp : (1-(1/2 : ℝ)) = 1/2 := by norm_num
  rw [hcomp, hhalf]
  ring

#print axioms balanced_swap_loss
#print axioms balanced_swap_loss_attained
end SwapLogLoss

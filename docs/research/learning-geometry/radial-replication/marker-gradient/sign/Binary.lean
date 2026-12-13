import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
namespace Binary
theorem tangent (p r : ℝ) (hp : 0 < p) (hr : 0 < r) :
    (1 + 8*(1-r) + Real.log p)*r^8 ≤ p := by
  have h := Real.log_le_sub_one_of_pos (show 0 < p / r^8 by positivity)
  rw [Real.log_div hp.ne' (by positivity), Real.log_pow] at h
  have h' : 1 + 8*(1-r) + Real.log p ≤ p/r^8 := by
    norm_num at h
    linarith [Real.log_le_sub_one_of_pos hr]
  exact (le_div_iff₀ (by positivity : 0 < r^8)).mp h'

theorem error (p : ℝ) (hp : 0 < p) (h1 : p ≤ 1) :
    2*(1-p)^2 ≤ -Real.log p := by
  by_cases a : p ≤ 1/5
  · have h := tangent p (4/5) hp (by norm_num)
    nlinarith [mul_nonneg hp.le (sub_nonneg.mpr a)]
  by_cases b : p ≤ 1/2
  · have h := tangent p (9/10) hp (by norm_num)
    nlinarith [mul_nonneg (sub_nonneg.mpr (le_of_not_ge a)) (sub_nonneg.mpr b)]
  nlinarith [Real.log_le_sub_one_of_pos hp, mul_nonneg (sub_nonneg.mpr (le_of_not_ge b)) (sub_nonneg.mpr h1)]
#print axioms tangent
#print axioms error
end Binary

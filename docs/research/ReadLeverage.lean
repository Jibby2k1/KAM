import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace ReadLeverage

/-- A change within editable mass reaches the predictor multiplied
    by the initial responsibility of that mass for the token. -/
theorem change_ratio (p b r : ℝ) (hp : p ≠ 0) :
    (p + b * (r - 1)) / p = 1 + (b / p) * (r - 1) := by
  field_simp [hp]

theorem log_gain (p b r : ℝ) (hp : 0 < p) (hn : 0 < p + b * (r - 1)) :
    Real.log (p + b * (r - 1)) - Real.log p =
      Real.log (1 + (b / p) * (r - 1)) := by
  rw [← Real.log_div hn.ne' hp.ne', change_ratio p b r hp.ne']

/-- Predictive gain shrinks toward zero for an improving conditional
    change when the editable component has responsibility at most one. -/
theorem positive_attenuation (rho r : ℝ) (h0 : 0 ≤ rho) (h1 : rho ≤ 1)
    (hr : 1 ≤ r) :
    0 ≤ Real.log (1 + rho * (r - 1)) ∧
      Real.log (1 + rho * (r - 1)) ≤ Real.log r := by
  have h : 0 ≤ r - 1 := sub_nonneg.mpr hr
  have p : 0 ≤ rho * (r - 1) := mul_nonneg h0 h
  have u : rho * (r - 1) ≤ 1 * (r - 1) := mul_le_mul_of_nonneg_right h1 h
  constructor
  · exact Real.log_nonneg (by linarith)
  · exact Real.log_le_log (by linarith) (by linarith)

/-- Two occurrence scores interchanged within the same mean are
    indistinguishable at the token interface. -/
theorem alias_mean (a b other n : ℝ) :
    (a + b + other) / n = (b + a + other) / n := by rw [add_comm a b]

end ReadLeverage

#print axioms ReadLeverage.change_ratio
#print axioms ReadLeverage.log_gain
#print axioms ReadLeverage.positive_attenuation
#print axioms ReadLeverage.alias_mean

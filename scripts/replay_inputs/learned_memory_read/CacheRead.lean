import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace CacheRead

/-- Exact change in correct mass when one normalized candidate weight is multiplied by s. -/
theorem correct_mass_update (mass alpha c s : ℝ)
    (hnorm : 1+(s-1)*alpha ≠ 0) :
    (mass+(s-1)*alpha*c)/(1+(s-1)*alpha)-mass =
      (s-1)*alpha*(c-mass)/(1+(s-1)*alpha) := by
  field_simp [hnorm]
  ring

theorem correct_mass_derivative_sign (mass alpha c s : ℝ)
    (ha : 0 ≤ alpha) (hc : mass ≤ c) (hs : 1 ≤ s) :
    0 ≤ (s-1)*alpha*(c-mass)/(1+(s-1)*alpha) := by
  have h1 : 0 ≤ s-1 := sub_nonneg.mpr hs
  have h2 : 0 ≤ c-mass := sub_nonneg.mpr hc
  have h3 := mul_nonneg h1 ha
  exact div_nonneg (mul_nonneg h3 h2) (by linarith)

/-- Multiplying every weight by one positive factor preserves any grouped mass. -/
theorem grouped_score_shift (correct total s : ℝ) (hs : s ≠ 0) (ht : total ≠ 0) :
    (s*correct)/(s*total) = correct/total := by
  apply (div_eq_div_iff (mul_ne_zero hs ht) ht).2
  ring

/-- At matched trust, an unsupported target has no score-map dependence. -/
theorem unsupported_prediction (base trust mix : ℝ) :
    (1-trust)*base + trust*((1-mix)*base+mix*0) = (1-trust*mix)*base := by
  ring

/-- On an unsupported target, reducing trust cannot reduce predictive mass. -/
theorem unsupported_trust (base a b mix : ℝ) (hbase : 0 ≤ base)
    (hmix : 0 ≤ mix) (htrust : a ≤ b) :
    (1-b*mix)*base ≤ (1-a*mix)*base := by
  have h := mul_le_mul_of_nonneg_right htrust hmix
  exact mul_le_mul_of_nonneg_right (by linarith) hbase

end CacheRead

#print axioms CacheRead.correct_mass_update
#print axioms CacheRead.correct_mass_derivative_sign
#print axioms CacheRead.grouped_score_shift
#print axioms CacheRead.unsupported_prediction
#print axioms CacheRead.unsupported_trust

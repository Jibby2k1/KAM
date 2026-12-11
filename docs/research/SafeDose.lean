import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

namespace SafeDose

/-- A symmetric finite-dose comparison. Only the measured losses enter. -/
theorem signed_dose_beats_zero_iff (low base high : ℝ) :
    min low high < base ↔ low + high - 2 * base < |high - low| := by
  by_cases h : low ≤ high
  · rw [min_eq_left h, abs_of_nonneg (sub_nonneg.mpr h)]
    constructor <;> intro h' <;> linarith
  · have h' : high ≤ low := le_of_lt (lt_of_not_ge h)
    rw [min_eq_right h', abs_of_nonpos (sub_nonpos.mpr h')]
    constructor <;> intro h'' <;> linarith

/-- Choose the descent sign only if its predicted slope clears curvature and error. -/
theorem guarded_positive (g estimate b step err : ℝ)
    (hs : 0 < step) (he : |estimate - g| ≤ err)
    (hg : b * step / 2 + err < estimate) :
    -g * step + b * step ^ 2 / 2 < 0 := by
  have bound : estimate - g ≤ err := (abs_le.mp he).2
  have slack : 0 < g - b * step / 2 := by linarith
  nlinarith [mul_pos hs slack]

theorem guarded_negative (g estimate b step err : ℝ)
    (hs : 0 < step) (he : |estimate - g| ≤ err)
    (hg : estimate < -(b * step / 2 + err)) :
    g * step + b * step ^ 2 / 2 < 0 := by
  have bound : -err ≤ estimate - g := (abs_le.mp he).1
  have slack : 0 < -g - b * step / 2 := by linarith
  nlinarith [mul_pos hs slack]

#print axioms signed_dose_beats_zero_iff
#print axioms guarded_positive
#print axioms guarded_negative
end SafeDose

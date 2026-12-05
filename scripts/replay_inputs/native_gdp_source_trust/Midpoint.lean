import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace GDPRevision

theorem squared_error_difference (a b y : ℝ) :
    (b - y)^2 - (a - y)^2 = 2 * (a - b) * (y - (a + b) / 2) := by
  ring

theorem higher_forecast_wins_iff (a b y : ℝ) (hne : b < a) :
    (a - y)^2 < (b - y)^2 ↔ (a + b) / 2 < y := by
  have h : 0 < 2 * (a - b) := mul_pos (by norm_num) (sub_pos.mpr hne)
  rw [← sub_pos, squared_error_difference, mul_pos_iff_of_pos_left h, sub_pos]

theorem signed_slot_bound (gain update : ℝ) (h : |gain| ≤ 1) :
    |gain * update| ≤ |update| := by
  rw [abs_mul]
  exact mul_le_of_le_one_left (abs_nonneg _) h

end GDPRevision

#print axioms GDPRevision.squared_error_difference
#print axioms GDPRevision.higher_forecast_wins_iff
#print axioms GDPRevision.signed_slot_bound

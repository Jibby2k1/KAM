import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace ReliabilityFilter

noncomputable def predict (hazard p : ℝ) : ℝ := hazard + (1 - 2 * hazard) * p

noncomputable def observeZero (p r : ℝ) : ℝ :=
  (p * (1 - r)) / ((p * (1 - r)) + (1 - p) * r)

theorem neutral_report (p : ℝ) : observeZero p (1 / 2) = p := by
  unfold observeZero
  have h : p * (1 - 1 / 2) + (1 - p) * (1 / 2) = 1 / 2 := by ring
  rw [h]
  norm_num

theorem reliable_contradiction {p r : ℝ} (hp : 0 < p) (hP : p < 1)
    (hr : 1 / 2 < r) (hR : r ≤ 1) :
    observeZero p r < p := by
  have hD : 0 < p * (1 - r) + (1 - p) * r := by
    exact add_pos_of_nonneg_of_pos (mul_nonneg hp.le (sub_nonneg.mpr hR))
      (mul_pos (sub_pos.mpr hP) (by linarith))
  unfold observeZero
  apply (div_lt_iff₀ hD).mpr
  have h : 0 < p * (1 - p) * (2 * r - 1) :=
    mul_pos (mul_pos hp (sub_pos.mpr hP)) (by linarith)
  nlinarith only [h]

theorem hazard_forecast_difference (hazard p q : ℝ) :
    predict hazard p - predict hazard q = (1 - 2 * hazard) * (p - q) := by
  unfold predict
  ring

end ReliabilityFilter

#print axioms ReliabilityFilter.neutral_report
#print axioms ReliabilityFilter.reliable_contradiction
#print axioms ReliabilityFilter.hazard_forecast_difference

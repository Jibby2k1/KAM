import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace CapacityMixture

/-- Affine current-read path from a narrow baseline using signed difference d. -/
def mixture (p d a : ℝ) : ℝ := p + a * d

/-- Difference of the negative-log score slopes at two mixture weights.
The formula applies whenever both probabilities are positive. -/
theorem scoreSlopeDifference (p d a b : ℝ)
    (ha : 0 < mixture p d a) (hb : 0 < mixture p d b) :
    -d / mixture p d b - (-d / mixture p d a) =
      (b-a) * d^2 / (mixture p d a * mixture p d b) := by
  field_simp [ha.ne',hb.ne']
  unfold mixture
  ring

theorem monotoneScoreSlope (p d a b : ℝ)
    (ha : 0 < mixture p d a) (hb : 0 < mixture p d b) (h : a ≤ b) :
    -d / mixture p d a ≤ -d / mixture p d b := by
  apply sub_nonneg.mp
  rw [scoreSlopeDifference p d a b ha hb]
  exact div_nonneg (mul_nonneg (sub_nonneg.mpr h) (sq_nonneg d)) (mul_nonneg ha.le hb.le)

end CapacityMixture

#print axioms CapacityMixture.scoreSlopeDifference
#print axioms CapacityMixture.monotoneScoreSlope

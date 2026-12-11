import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace ContinuationDose

theorem mix_floor (p copy : ℝ) (hc : 0 ≤ copy) :
    (7 : ℝ) / 8 * p ≤ (7 : ℝ) / 8 * p + copy / 8 := by
  linarith

/-- If the same-occurrence residual assigns zero mass to the answer,
    the fixed one-eighth dose incurs a model-independent log-loss cost. -/
theorem unsupported_cost (p : ℝ) (hp : 0 < p) :
    Real.log p - Real.log ((7 : ℝ) / 8 * p) = Real.log ((8 : ℝ) / 7) := by
  have hq : 0 < (7 : ℝ) / 8 * p := by positivity
  rw [← Real.log_div hp.ne' hq.ne']
  congr 1
  field_simp [hp.ne']

theorem same_support_cost (p first second : ℝ) (h1 : first = 0)
    (h2 : second = 0) :
    (7 : ℝ) / 8 * p + first / 8 = (7 : ℝ) / 8 * p + second / 8 := by
  simp [h1, h2]

end ContinuationDose

#print axioms ContinuationDose.mix_floor
#print axioms ContinuationDose.unsupported_cost
#print axioms ContinuationDose.same_support_cost

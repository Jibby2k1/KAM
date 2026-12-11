import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring

namespace ConditionalGain

/-- Factor the predictive log-score gain through two intermediate laws. -/
theorem log_gain (q r ps psv : ℝ) (hq : 0 < q) (hr : 0 < r)
    (hs : 0 < ps) (hsv : 0 < psv) :
    Real.log (r / q) =
      Real.log (psv / ps) + Real.log (ps / q) - Real.log (psv / r) := by
  rw [Real.log_div hr.ne' hq.ne', Real.log_div hsv.ne' hs.ne',
      Real.log_div hs.ne' hq.ne', Real.log_div hsv.ne' hr.ne']
  ring

end ConditionalGain

#print axioms ConditionalGain.log_gain

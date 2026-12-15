import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Linarith
namespace Tilt
open Real
-- Each row assigns probability p or q to the observed token. A shared
-- multiplicative weight w on that token cancels from the interaction.
theorem cancel (p q w z u : ℝ) (hp : 0 < p) (hq : 0 < q) (hw : 0 < w)
    (hz : 0 < z) (hu : 0 < u) :
    ((-log (p*w/z)) - (-log p)) + ((-log q) - (-log (q*w/u))) =
    log z - log u := by
  rw [log_div (mul_pos hp hw).ne' hz.ne', log_div (mul_pos hq hw).ne' hu.ne',
      log_mul hp.ne' hw.ne', log_mul hq.ne' hw.ne']
  ring

-- Raw masses for the same target and two alternatives, tilt weights (1,2,1/2).
noncomputable def original (x y : ℝ) : ℝ := 4 / (4 + x + y)
noncomputable def replacement (x y : ℝ) : ℝ := 4 / (4 + 2*x + y/2)

theorem exampleFlip :
    original 5 1 = original 1 5 ∧
    -log (original 5 1) < -log (replacement 5 1) ∧
    -log (replacement 1 5) < -log (original 1 5) := by
  unfold original replacement
  refine ⟨by norm_num, neg_lt_neg (log_lt_log (by norm_num) (by norm_num)),
    neg_lt_neg (log_lt_log (by norm_num) (by norm_num))⟩
end Tilt
#print axioms Tilt.cancel
#print axioms Tilt.exampleFlip

import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.Linarith

namespace RoundedRankMargin

/-- Separate certified score errors can be added to decide whether
rounding can close a strict adjacent gap. -/
theorem strict_of_gap_gt_error (left right roundedLeft roundedRight eLeft eRight : ℝ)
    (leftError : |roundedLeft-left| ≤ eLeft)
    (rightError : |roundedRight-right| ≤ eRight)
    (gap : eLeft+eRight < right-left) :
    roundedLeft < roundedRight := by
  have l := (abs_le.mp leftError).2
  have r := (abs_le.mp rightError).1
  linarith

/-- If two exact scores tie, rounding preserves the tie precisely when
the additive errors agree. -/
theorem tie_iff_equal_errors (score roundedLeft roundedRight : ℝ) :
    roundedLeft = roundedRight ↔ roundedLeft-score = roundedRight-score := by
  constructor <;> intro h <;> linarith

end RoundedRankMargin

#print axioms RoundedRankMargin.strict_of_gap_gt_error
#print axioms RoundedRankMargin.tie_iff_equal_errors

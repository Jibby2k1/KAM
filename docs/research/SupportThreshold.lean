import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

namespace KAM.SupportThreshold

/-- If the true token favors the first branch by `gain` and
another token favors the second by `cost`, the reference
must place enough weight on the true token to choose correctly. -/
theorem two_token_sign_threshold (weight gain cost : ℝ) (positive : 0 < gain + cost) :
    0 < weight * gain - (1 - weight) * cost ↔ cost / (gain + cost) < weight := by
  rw [div_lt_iff₀ positive]
  constructor <;> intro h <;> nlinarith only [h]

/-- Positive support for the true token can coexist with a wrong
reference preference, despite a strictly positive true gain. -/
theorem positive_support_wrong_sign :
    0 < (1/4 : ℝ) ∧ (1/4 : ℝ) < 1 ∧ (1/4 : ℝ)*1 - (1-1/4)*2 < 0 := by
  norm_num

end KAM.SupportThreshold

#print axioms KAM.SupportThreshold.two_token_sign_threshold
#print axioms KAM.SupportThreshold.positive_support_wrong_sign

import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

namespace SingleTokenBias

/-- Changing one softmax weight leaves conditional odds within the complement
unchanged. Here v is the total weight of the complement. -/
theorem conditional_complement_unchanged (u v w multiplier : ℝ)
    (hu : 0 < u) (hv : 0 < v) (hm : 0 < multiplier) :
    (w / (multiplier*u+v)) / (v / (multiplier*u+v)) = w/v := by
  have hz : multiplier*u+v ≠ 0 := ne_of_gt (add_pos (mul_pos hm hu) hv)
  field_simp [hz, hv.ne']

/-- The pre-normalization tilt multiplies the odds of the selected token
against its entire complement by exactly the same factor. -/
theorem selected_odds_multiplier (u v multiplier : ℝ)
    (hu : 0 < u) (hv : 0 < v) (hm : 0 < multiplier) :
    (multiplier*u / (multiplier*u+v)) / (v / (multiplier*u+v)) =
      multiplier * (u/v) := by
  have hz : multiplier*u+v ≠ 0 := ne_of_gt (add_pos (mul_pos hm hu) hv)
  field_simp [hz, hv.ne']

end SingleTokenBias

#print axioms SingleTokenBias.conditional_complement_unchanged
#print axioms SingleTokenBias.selected_odds_multiplier

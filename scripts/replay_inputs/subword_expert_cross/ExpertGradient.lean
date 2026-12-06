import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace ExpertGradient

def mixed (g b c : ℝ) : ℝ := (1-g)*b+g*c
noncomputable def slope (g b c w hit : ℝ) : ℝ := -g*w*(hit-c)/mixed g b c

/-- The same candidate under two local experts changes only its row scale. -/
theorem change_expert_same_row_direction (g a b c w hit : ℝ)
    (ha : 0 < mixed g a c) (hb : 0 < mixed g b c) :
    slope g b c w hit =
      (mixed g a c / mixed g b c)*slope g a c w hit := by
  unfold slope
  field_simp [ha.ne',hb.ne']

theorem row_ratio_positive (g a b c : ℝ)
    (ha : 0 < mixed g a c) (hb : 0 < mixed g b c) :
    0 < mixed g a c / mixed g b c := div_pos ha hb

theorem unsupported_score_flat (g b w : ℝ) : slope g b 0 w 0 = 0 := by simp [slope]

/-- A larger cached correct probability always helps the current token at fixed gate. -/
theorem fixed_gate_prediction_order (g b c d : ℝ) (positive : 0 < g) :
    mixed g b c < mixed g b d ↔ c < d := by
  unfold mixed
  rw [add_lt_add_iff_left,mul_lt_mul_left positive]

/-- Row scales of opposite evidence can reverse an aggregate coefficient direction.
    Both experts use the same cache probability and equal cache mixture weight. -/
theorem reweighting_sign_flip :
    slope (1/4) (1/8) (1/2) (1/2) 1 + slope (1/4) (3/4) (1/2) (1/2) 0 < 0 ∧
    0 < slope (1/4) (3/4) (1/2) (1/2) 1 + slope (1/4) (1/8) (1/2) (1/2) 0 := by
  norm_num [slope,mixed]

end ExpertGradient

#print axioms ExpertGradient.change_expert_same_row_direction
#print axioms ExpertGradient.row_ratio_positive
#print axioms ExpertGradient.unsupported_score_flat
#print axioms ExpertGradient.fixed_gate_prediction_order
#print axioms ExpertGradient.reweighting_sign_flip

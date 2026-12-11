import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace AmplitudeSurrogate

/-- A fitted local loss model for an intervention amplitude. -/
noncomputable def loss (c g b a : ℝ) : ℝ := c + g*a + b*a^2/2

theorem symmetric_slope (c g b h : ℝ) (hn : h ≠ 0) :
    (loss c g b h - loss c g b (-h))/(2*h) = g := by
  unfold loss
  field_simp; ring

theorem symmetric_curvature (c g b h : ℝ) (hn : h ≠ 0) :
    (loss c g b h + loss c g b (-h) - 2*loss c g b 0)/h^2 = b := by
  unfold loss
  field_simp; ring

/-- For positive curvature the gap to the stationary point is a square. -/
theorem gap_at_stationary (c g b a : ℝ) (hb : b ≠ 0) :
    loss c g b a - loss c g b (-g/b) = b*(a+g/b)^2/2 := by
  unfold loss
  field_simp; ring

theorem stationary_minimizes (c g b a : ℝ) (hb : 0 < b) :
    loss c g b (-g/b) ≤ loss c g b a := by
  rw [← sub_nonneg, gap_at_stationary c g b a hb.ne']
  exact div_nonneg (mul_nonneg (le_of_lt hb) (sq_nonneg _)) (by norm_num)

#print axioms symmetric_slope
#print axioms symmetric_curvature
#print axioms gap_at_stationary
#print axioms stationary_minimizes
end AmplitudeSurrogate

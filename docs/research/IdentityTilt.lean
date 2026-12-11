import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace IdentityTilt

/-- Rewriting the exponential tilt through its changes makes the
    identity start exact, and keeps the same normalized receiver. -/
theorem centered_reallocation (w r mean : ℝ) (h : 1 + mean ≠ 0) :
    w * (1 + r) / (1 + mean) - w = w * (r - mean) / (1 + mean) := by
  field_simp [h]
  ring

theorem identity_start (w : ℝ) :
    w * ((0 : ℝ) - 0) / (1 + 0) = 0 := by simp

/-- The first-order shift can be nonzero even at an identity start.
    Two positive token weights see a nonzero shift exactly when the
    two candidate score directions disagree. -/
theorem tangent_nonzero_iff (a b u v : ℝ) (ha : 0 < a) (hb : 0 < b) :
    a * (u - (a*u+b*v)/(a+b)) ≠ 0 ↔ u ≠ v := by
  have hab : 0 < a+b := add_pos ha hb
  have diff : a * (u - (a*u+b*v)/(a+b)) = (a*b/(a+b))*(u-v) := by
    field_simp [hab.ne']
    ring
  rw [diff]
  simp [div_ne_zero (mul_pos ha hb).ne' hab.ne', sub_ne_zero]

end IdentityTilt

#print axioms IdentityTilt.centered_reallocation
#print axioms IdentityTilt.identity_start
#print axioms IdentityTilt.tangent_nonzero_iff

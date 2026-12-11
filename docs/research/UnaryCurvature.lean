import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

namespace UnaryCurvature

/-- After taking the binary-logit second derivative analytically,
    this is its signed curvature factor. Multiplying by the
    positive native and complement probabilities preserves its sign. -/
theorem binary_factor (a p m : ℝ) (h : a * p + m ≠ 0) :
    p - (1 - a * p / (a * p + m)) * (1 - p) =
      (a * p^2 + 2 * m * p - m) / (a * p + m) := by
  generalize hd : a * p + m = d at h ⊢
  field_simp [h]
  rw [← hd]
  ring

theorem floor_curvature_positive (tau p : ℝ) (ht : 0 < tau) (hp : 0 < p) (hq : p < 1) :
    0 < tau * (p * (1 - p)) :=
  mul_pos ht (mul_pos hp (sub_pos.mpr hq))

end UnaryCurvature

#print axioms UnaryCurvature.binary_factor
#print axioms UnaryCurvature.floor_curvature_positive

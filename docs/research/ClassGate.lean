import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace ClassGate

/-- For fixed local mass b and memory mass r, the fraction of
    complete directional Fisher curvature retained by an emitted
    token grows with its memory-branch mixture weight. -/
theorem relative_retention_mono (b r g h : ℝ) (hb : 0 ≤ b)
    (hgh : g ≤ h) (hs : 0 < b + g * (r - b))
    (ht : 0 < b + h * (r - b)) :
    g / (b + g * (r - b)) ≤ h / (b + h * (r - b)) := by
  apply (div_le_div_iff₀ hs ht).2
  have inequality : g * b ≤ h * b := mul_le_mul_of_nonneg_right hgh hb
  calc
    g * (b + h * (r - b)) = g * b + g * h * (r - b) := by ring
    _ ≤ h * b + g * h * (r - b) := add_le_add_right inequality _
    _ = h * (b + g * (r - b)) := by ring

end ClassGate

#print axioms ClassGate.relative_retention_mono

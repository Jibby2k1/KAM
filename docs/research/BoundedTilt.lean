import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace BoundedTilt

/-- The common minimum tilt factor can be canceled from the normalization.
    With a max/min ratio of two, the tilted mass of a correct token is
    at most twice its original mass, and that of all others is at least
    their original mass. The endpoints attain the displayed upper bound. -/
theorem target_bound (m n a b : ℝ) (hm : 0 ≤ m) (hn : 0 ≤ n)
    (hMass : 0 < m + n) (ha : a ≤ 2 * m) (hb : n ≤ b)
    (hTilted : 0 < a + b) :
    (m + n) * a / (a + b) ≤ (m + n) * (2 * m) / (2 * m + n) := by
  have hEndpoint : 0 < 2 * m + n := by linarith
  have hCross : a * n ≤ (2 * m) * b :=
    (mul_le_mul_of_nonneg_right ha hn).trans
      (mul_le_mul_of_nonneg_left hb (by linarith))
  apply (div_le_div_iff₀ hTilted hEndpoint).2
  calc
    (m + n) * a * (2 * m + n) = (m + n) * (a * (2 * m) + a * n) := by ring
    _ ≤ (m + n) * (a * (2 * m) + (2 * m) * b) :=
      mul_le_mul_of_nonneg_left (add_le_add_left hCross _) hMass.le
    _ = (m + n) * (2 * m) * (a + b) := by ring

end BoundedTilt

#print axioms BoundedTilt.target_bound

import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace KAM.LocalDirection

/-- Projecting onto the first coordinate removes exactly the squared second coordinate. -/
theorem removed_energy (x y : ℝ) :
    (x*x + y*y) - x*x = y*y := by ring

/-- A linear readout can reverse preference within a projection fiber,
even when the full residual norms also match. -/
theorem equal_projection_equal_norm_opposite_readout
    (observed hidden weight : ℝ) (nonzero : 0 < hidden * weight) :
    observed*observed + hidden*hidden =
        observed*observed + (-hidden)*(-hidden) ∧
      0 < weight*hidden ∧ weight*(-hidden) < 0 := by
  constructor
  · ring
  · rw [mul_comm] at nonzero
    constructor
    · exact nonzero
    · simpa [mul_neg] using neg_neg_of_pos nonzero

/-- Same-direction norm matching preserves the sign of a linear readout. -/
theorem positive_rescale_sign (margin dose : ℝ) (positive : 0 < dose) :
    0 < dose*margin ↔ 0 < margin := by
  constructor
  · intro h
    by_contra nh
    exact (not_lt_of_ge (mul_nonpos_of_nonneg_of_nonpos positive.le (le_of_not_gt nh))) h
  · exact mul_pos positive

end KAM.LocalDirection

#print axioms KAM.LocalDirection.removed_energy
#print axioms KAM.LocalDirection.equal_projection_equal_norm_opposite_readout
#print axioms KAM.LocalDirection.positive_rescale_sign

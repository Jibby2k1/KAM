import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace KAM.PreferenceMoment

/-- A signed feature and its signed target both flip under candidate exchange. -/
theorem pair_exchange_preserves_cross_moment (feature label : ℝ) :
    (-feature) * (-label) = feature * label := by ring

/-- In one fixed direction, squared-error improvement is determined by the
signed feature-label cross-moment and the feature's second moment. -/
theorem loss_decomposition (second cross weight : ℝ) (pos : 0 < second) :
    second * weight^2 - 2 * cross * weight =
      second * (weight - cross/second)^2 - cross^2/second := by
  field_simp [ne_of_gt pos]
  ring

theorem univariate_linear_optimality (second cross weight : ℝ) (pos : 0 < second) :
    -(cross^2/second) ≤ second * weight^2 - 2 * cross * weight := by
  rw [loss_decomposition second cross weight pos]
  have n : 0 ≤ second * (weight-cross/second)^2 := by positivity
  exact le_sub_iff_add_le.mpr (by simpa using n)

end KAM.PreferenceMoment

#print axioms KAM.PreferenceMoment.pair_exchange_preserves_cross_moment
#print axioms KAM.PreferenceMoment.loss_decomposition
#print axioms KAM.PreferenceMoment.univariate_linear_optimality

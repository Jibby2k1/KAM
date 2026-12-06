import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace AppendMass

/-- Joining two disjoint pools uses the added pool's weight fraction times the
difference between their correct-token proportions. -/
theorem append_probability_delta (oldMass addedMass oldRate addedRate : ℝ)
    (ho : 0 < oldMass) (ha : 0 ≤ addedMass) :
    (oldMass * oldRate + addedMass * addedRate) / (oldMass + addedMass) - oldRate =
    (addedMass / (oldMass + addedMass)) * (addedRate - oldRate) := by
  have hn : oldMass + addedMass ≠ 0 := (add_pos_of_pos_of_nonneg ho ha).ne'
  field_simp
  ring

/-- Adding a positive-weight pool helps precisely when its conditional success
rate exceeds the old pool's success rate. -/
theorem append_improves_iff (oldMass addedMass oldRate addedRate : ℝ)
    (ho : 0 < oldMass) (ha : 0 < addedMass) :
    oldRate < (oldMass * oldRate + addedMass * addedRate) / (oldMass + addedMass) ↔
      oldRate < addedRate := by
  have h := append_probability_delta oldMass addedMass oldRate addedRate ho ha.le
  have hp : 0 < addedMass / (oldMass + addedMass) := div_pos ha (add_pos ho ha)
  rw [← sub_pos, h]
  constructor
  · intro hpos
    by_contra hbad
    have hn := mul_nonpos_of_nonneg_of_nonpos hp.le (sub_nonpos.mpr (le_of_not_gt hbad))
    exact (not_lt_of_ge hn) hpos
  · intro hpos
    exact mul_pos hp (sub_pos.mpr hpos)

end AppendMass

#print axioms AppendMass.append_probability_delta
#print axioms AppendMass.append_improves_iff

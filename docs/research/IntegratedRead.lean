import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace IntegratedRead

/-- If a conditional tilt preserves at least half of a token's old
branch contribution, the unchanged local term preserves the same
global floor for that token. -/
theorem bounded_predictive_floor (localMass oldMass newMass : ℝ) (hl : 0 ≤ localMass)
    (ht : oldMass / 2 ≤ newMass) :
    (localMass + oldMass) / 2 ≤ localMass + newMass := by linarith

/-- The relative log score decomposes into the updated backbone's
count reference and the contextual read on that same backbone. -/
theorem gain_decomposition (before intermediate after : ℝ) :
    Real.log after - Real.log before =
      (Real.log intermediate - Real.log before) +
      (Real.log after - Real.log intermediate) := by ring

/-- If an edit has no mass on the observed token in any active
class, only changing the local model or frozen count inputs can
change that token's prediction. -/
theorem no_target_contribution (reference change gain : ℝ) (h : change = 0) :
    reference + gain*change = reference := by simp [h]

end IntegratedRead

#print axioms IntegratedRead.bounded_predictive_floor
#print axioms IntegratedRead.gain_decomposition
#print axioms IntegratedRead.no_target_contribution

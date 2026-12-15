import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
namespace SignEffect
variable (pos neg base : ℝ)
noncomputable def signed := (neg - pos) / 2
noncomputable def cost := (pos + neg) / 2 - base
theorem saving : base - pos = signed pos neg - cost pos neg base := by
  unfold signed cost
  ring
theorem improves : pos < base ↔ cost pos neg base < signed pos neg := by
  have h := saving pos neg base
  constructor <;> intro k <;> linarith
theorem convex (h : 2*base ≤ pos+neg) (better : pos < base) :
    pos < neg ∧ 0 < signed pos neg := by
  unfold signed
  constructor <;> linarith
end SignEffect
#print axioms SignEffect.saving
#print axioms SignEffect.improves
#print axioms SignEffect.convex

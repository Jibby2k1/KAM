import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

namespace CrossedRead

noncomputable def decoder (ii ir ri rr : ℝ) : ℝ := ((ii-ri)+(ir-rr))/2
noncomputable def cache (ii ir ri rr : ℝ) : ℝ := ((ii-ir)+(ri-rr))/2
def interaction (ii ir ri rr : ℝ) : ℝ := (ii-ri)-(ir-rr)

/-- Averaging the two intervention orders allocates the diagonal difference exactly. -/
theorem equal_order_allocation (ii ir ri rr : ℝ) :
    decoder ii ir ri rr + cache ii ir ri rr = ii - rr := by
  unfold decoder cache
  ring

/-- The interaction is the same difference of effects when changing the cache first. -/
theorem interaction_symmetric (ii ir ri rr : ℝ) :
    interaction ii ir ri rr = (ii-ir)-(ri-rr) := by
  unfold interaction
  ring

/-- When the interaction vanishes, both orders give the same decoder contribution. -/
theorem no_interaction_decoder (ii ir ri rr : ℝ) (h : interaction ii ir ri rr = 0) :
    decoder ii ir ri rr = ii-ri := by
  calc
    decoder ii ir ri rr = (ii-ri) - interaction ii ir ri rr / 2 := by
      unfold decoder interaction
      ring
    _ = ii-ri := by rw [h]; ring

#print axioms equal_order_allocation
#print axioms interaction_symmetric
#print axioms no_interaction_decoder

end CrossedRead

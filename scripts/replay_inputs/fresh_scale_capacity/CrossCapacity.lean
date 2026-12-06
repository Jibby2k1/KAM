import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

namespace CrossCapacity

/-- Correct-token probability after the fresh and retained branches are mixed. -/
def read (fresh retained gate : ℝ) : ℝ :=
  (1 - gate) * fresh + gate * retained

theorem zero_retained_gate (fresh retained : ℝ) :
    read fresh retained 0 = fresh := by unfold read; ring

theorem change_only_current (freshSmall freshLarge retained gate : ℝ) :
    read freshLarge retained gate - read freshSmall retained gate =
      (1 - gate) * (freshLarge - freshSmall) := by unfold read; ring

/-- The probability interaction comes from how the earlier posterior changes
the weight of the current mixture. It is separate from the NLL interaction. -/
theorem capacity_interaction
    (freshSmall freshLarge heldSmall heldLarge gateSmall gateLarge : ℝ) :
    (read freshLarge heldLarge gateLarge - read freshSmall heldLarge gateLarge) -
    (read freshLarge heldSmall gateSmall - read freshSmall heldSmall gateSmall) =
    (gateSmall - gateLarge) * (freshLarge - freshSmall) := by unfold read; ring

theorem probability_bounds (fresh held gate : ℝ)
    (hf : 0 ≤ fresh) (hf1 : fresh ≤ 1) (hh : 0 ≤ held) (hh1 : held ≤ 1)
    (hg : 0 ≤ gate) (hg1 : gate ≤ 1) :
    0 ≤ read fresh held gate ∧ read fresh held gate ≤ 1 := by
  unfold read
  constructor
  · exact add_nonneg (mul_nonneg (sub_nonneg.mpr hg1) hf) (mul_nonneg hg hh)
  · have a := mul_le_mul_of_nonneg_left hf1 (sub_nonneg.mpr hg1)
    have b := mul_le_mul_of_nonneg_left hh1 hg
    linarith only [a,b]

end CrossCapacity

#print axioms CrossCapacity.zero_retained_gate
#print axioms CrossCapacity.change_only_current
#print axioms CrossCapacity.capacity_interaction
#print axioms CrossCapacity.probability_bounds

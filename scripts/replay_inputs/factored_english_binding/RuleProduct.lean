import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace KAM.FactoredEnglishBinding

/-- A common rule cannot supply opposite strict decisions for a fixed route. -/
theorem frozen_rule_cannot_flip (route rule : ℝ) :
    ¬ (0 < route * rule ∧ route * rule < 0) := by
  intro h
  linarith only [h.1,h.2]

/-- The second instruction reverses a strict decision when it reverses the gate. -/
theorem exchange_gate_reverses (route gate : ℝ) :
    route * (-gate) = -(route * gate) := by ring

/-- Holding the target semantics fixed while reversing the correspondence
order reverses the final score even when the instruction is recovered. -/
theorem exchange_route_reverses (route gate : ℝ) :
    (-route) * gate = -(route * gate) := by ring

theorem exchange_both_cancels (route gate : ℝ) :
    (-route) * (-gate) = route * gate := by ring

theorem removing_route_forces_tie (gate : ℝ) :
    (0 : ℝ) * gate = 0 := by ring

end KAM.FactoredEnglishBinding

#print axioms KAM.FactoredEnglishBinding.frozen_rule_cannot_flip
#print axioms KAM.FactoredEnglishBinding.exchange_gate_reverses
#print axioms KAM.FactoredEnglishBinding.exchange_route_reverses
#print axioms KAM.FactoredEnglishBinding.exchange_both_cancels
#print axioms KAM.FactoredEnglishBinding.removing_route_forces_tie

import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace KAM.OrderFlexibleBinding

/-- Two competing scalar evidence scores induce an orientation margin. -/
def margin (aligned crossed : ℝ) : ℝ := aligned - crossed

/-- Coordinate exchange reflects the score across the decision diagonal. -/
theorem exchange_reflects (aligned crossed : ℝ) :
    margin crossed aligned = -margin aligned crossed := by
  unfold margin
  ring

theorem common_shift_preserves (aligned crossed offset : ℝ) :
    margin (aligned + offset) (crossed + offset) = margin aligned crossed := by
  unfold margin
  ring

theorem strict_aligned_iff (aligned crossed : ℝ) :
    0 < margin aligned crossed ↔ crossed < aligned := by
  unfold margin
  exact sub_pos

/-- A one-orientation hypothesis set misses the exact correspondence when
the displayed clause order carries the other orientation. -/
theorem monotone_cannot_recover_both (inference : Bool → Bool)
    (h : ∀ context, inference context = false) :
    ¬ (inference false = false ∧ inference true = true) := by
  intro result
  have impossible : false = true := (h true).symm.trans result.2
  cases impossible

end KAM.OrderFlexibleBinding

#print axioms KAM.OrderFlexibleBinding.exchange_reflects
#print axioms KAM.OrderFlexibleBinding.common_shift_preserves
#print axioms KAM.OrderFlexibleBinding.strict_aligned_iff
#print axioms KAM.OrderFlexibleBinding.monotone_cannot_recover_both

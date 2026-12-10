import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

namespace KAM.SwapScore

variable {Input : Type*}

def flipScore (score : Input → Input → ℝ) (left right : Input) : ℝ :=
  score left right - score right left

theorem flipScore_swap (score : Input → Input → ℝ) (left right : Input) :
    flipScore score right left = -flipScore score left right := by
  unfold flipScore
  ring

theorem flipScore_self (score : Input → Input → ℝ) (item : Input) :
    flipScore score item item = 0 := by
  simp [flipScore]

theorem flipScore_invariant_shared_symmetric_term (score offset : Input → Input → ℝ)
    (symm : ∀ x y, offset x y = offset y x) (left right : Input) :
    flipScore (fun x y => score x y + offset x y) left right = flipScore score left right := by
  change (score left right + offset left right) - (score right left + offset right left) =
    score left right - score right left
  rw [symm right left]
  ring

/-- Antisymmetrization preserves expressivity over unrestricted real score functions. -/
theorem flipScore_represents (target : Input → Input → ℝ)
    (antisymm : ∀ x y, target y x = -target x y) (left right : Input) :
    flipScore (fun x y => target x y / 2) left right = target left right := by
  change target left right / 2 - target right left / 2 = target left right
  rw [antisymm left right]
  ring

#print axioms flipScore_swap
#print axioms flipScore_self
#print axioms flipScore_invariant_shared_symmetric_term
#print axioms flipScore_represents

end KAM.SwapScore

import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic.Ring
namespace Expert
theorem best (a b : ℝ) : min a b = (a+b-|a-b|)/2 := by
  rcases le_total a b with h | h
  · rw [min_eq_left h, abs_of_nonpos (sub_nonpos.mpr h)]
    ring
  · rw [min_eq_right h, abs_of_nonneg (sub_nonneg.mpr h)]
    ring

theorem opportunity (a b d : ℝ) :
    min a b - (a+b-d)/2 = (d-|a-b|)/2 := by
  rw [best]
  ring

theorem interchange (a b c d : ℝ) :
    min a b + min c d ≤ min (a+c) (b+d) :=
  le_min (add_le_add (min_le_left _ _) (min_le_left _ _))
    (add_le_add (min_le_right _ _) (min_le_right _ _))
end Expert
#print axioms Expert.best
#print axioms Expert.opportunity
#print axioms Expert.interchange

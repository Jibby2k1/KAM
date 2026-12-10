import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace KAM.SwapUtility

/-- The loss reduction of a weighted choice over keeping either
record with equal probability is a centered pair contrast. -/
theorem centered_gain (keep drop choose : ℝ) :
    (keep + drop) / 2 - (choose * keep + (1 - choose) * drop) =
      (choose - 1/2) * (drop - keep) := by
  ring

/-- The clearest possible pair orientation gains half the absolute
loss difference against an equal random choice. -/
theorem maximal_pair_gain (a b : ℝ) :
    (a+b)/2 - min a b = |b-a|/2 := by
  by_cases h : a ≤ b
  · rw [min_eq_left h, abs_of_nonneg (sub_nonneg.mpr h)]
    ring
  · have hb : b ≤ a := le_of_not_ge h
    rw [min_eq_right hb, abs_of_nonpos (sub_nonpos.mpr hb)]
    ring

/-- Two equally large opposing changes cancel in a full suffix average,
even though either half on its own has a nonzero preference. -/
theorem opposite_halves_cancel (a b : ℝ) (opposite : b = -a) :
    (a+b)/2 = 0 := by
  linarith

end KAM.SwapUtility

#print axioms KAM.SwapUtility.centered_gain
#print axioms KAM.SwapUtility.maximal_pair_gain
#print axioms KAM.SwapUtility.opposite_halves_cancel

import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

namespace OccurrenceContinuation

/-- Swapping latent occurrences that emit the same first token keeps
    the first-token mass and changes its successor only through the
    product of the route-weight and successor-likelihood differences. -/
theorem swap_difference (a b s t : ℝ) (hm : a + b ≠ 0) :
    (a * s + b * t) / (a + b) - (b * s + a * t) / (b + a) =
      (a - b) * (s - t) / (a + b) := by
  rw [add_comm b a]
  field_simp [hm]
  ring

theorem swap_invariant_iff (a b s t : ℝ) (hm : a + b ≠ 0) :
    (a * s + b * t) / (a + b) = (b * s + a * t) / (b + a) ↔
      a = b ∨ s = t := by
  rw [← sub_eq_zero, swap_difference a b s t hm]
  simp [div_eq_zero_iff, hm, mul_eq_zero, sub_eq_zero]

end OccurrenceContinuation

#print axioms OccurrenceContinuation.swap_difference
#print axioms OccurrenceContinuation.swap_invariant_iff

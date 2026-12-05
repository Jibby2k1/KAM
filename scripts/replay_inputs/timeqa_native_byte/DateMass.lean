import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace DateMass

-- a,b are the masses of records predicting the correct value, separated
-- into matching-date records and all others. A,B are the totals.
theorem correct_mass_improves_iff (a b A B k : ℝ)
    (hA : 0 < A) (hB : 0 < B) (boost : 1 < k) :
    (a + b) / (A + B) < (k * a + b) / (k * A + B) ↔ b * A < a * B := by
  have k_pos : 0 < k := by linarith
  rw [div_lt_div_iff₀ (add_pos hA hB) (add_pos (mul_pos k_pos hA) hB)]
  have delta :
      (k*a+b) * (A+B) - (a+b) * (k*A+B) = (k-1) * (a*B-b*A) := by ring
  constructor
  · intro h
    by_contra fail
    have nonpos : a*B-b*A ≤ 0 := by linarith
    have := mul_nonpos_of_nonneg_of_nonpos (show 0 ≤ k-1 by linarith) nonpos
    linarith
  · intro h
    have := mul_pos (show 0 < k-1 by linarith) (show 0 < a*B-b*A by linarith)
    linarith

theorem matching_share_increases (A B k : ℝ)
    (hA : 0 < A) (hB : 0 < B) (boost : 1 < k) :
    A / (A+B) < k*A / (k*A+B) := by
  have h := correct_mass_improves_iff A 0 A B k hA hB boost
  simpa using h.mpr (by simpa using mul_pos hA hB)

theorem frozen_mixture_preserves_order (base p q g : ℝ)
    (positive : 0 < g) :
    (1-g)*base+g*p < (1-g)*base+g*q ↔ p < q := by
  simp only [add_lt_add_iff_left, mul_lt_mul_left positive]

end DateMass

#print axioms DateMass.correct_mass_improves_iff
#print axioms DateMass.matching_share_increases
#print axioms DateMass.frozen_mixture_preserves_order

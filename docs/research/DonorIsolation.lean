import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace DonorIsolation

/-- At one fixed decoder and gate, a donor substitution changes
    the forecast by precisely the scaled external-count difference. -/
theorem fixed_dose_difference (p a q d : ℝ) :
    ((1-a)*p+a*q)-((1-a)*p+a*d) = a*(q-d) := by ring

theorem fixed_dose_order (p a q d : ℝ) (ha : 0 < a) :
    ((1-a)*p+a*d < (1-a)*p+a*q) ↔ d < q := by
  rw [← sub_pos, fixed_dose_difference]
  constructor
  · intro h
    by_contra! h'
    exact (not_lt_of_ge (mul_nonpos_of_nonneg_of_nonpos ha.le (sub_nonpos.mpr h'))) h
  · intro h
    exact mul_pos ha (sub_pos.mpr h)

end DonorIsolation

#print axioms DonorIsolation.fixed_dose_difference
#print axioms DonorIsolation.fixed_dose_order

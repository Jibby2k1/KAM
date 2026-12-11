import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace CreditThreshold

/-- The extra-credit threshold compares pure memory mass with
    the effective native mass, before the final normalizer. -/
theorem below_iff (native memory tau : ℝ) (h : 0 < native + memory) :
    native / (native + memory) < tau ↔ (1 - tau) * native < tau * memory := by
  rw [div_lt_iff₀ h]
  constructor <;> intro hcompare <;> nlinarith only [hcompare]

/-- The targeted extra derivative makes total native credit equal
    to the desired floor or the original credit, whichever is larger. -/
theorem floor_identity (r tau : ℝ) :
    r + max 0 (tau - r) = max r tau := by
  by_cases h : r ≤ tau
  · rw [max_eq_right (sub_nonneg.mpr h), max_eq_right h]
    ring
  · have h' : tau ≤ r := le_of_not_ge h
    rw [max_eq_left (sub_nonpos.mpr h'), max_eq_left h', add_zero]

end CreditThreshold

#print axioms CreditThreshold.below_iff
#print axioms CreditThreshold.floor_identity

import Mathlib.Algebra.Module.LinearMap.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith

namespace ActiveCorrection

variable {E : Type*} [AddCommGroup E] [Module ℝ E]

noncomputable def dose (g : E →ₗ[ℝ] ℝ) (c r : E) : ℝ :=
  max 0 (g c) / g r

/-- The adjustment removes a positive first-order effect on active loss.
    Starting from an ordinary direction d only changes the baseline. -/
theorem relative_effect (g : E →ₗ[ℝ] ℝ) (d c r : E) (hr : 0 < g r) :
    g (d + (c - dose g c r • r)) - g d = min 0 (g c) := by
  simp only [map_add, map_sub, map_smul, smul_eq_mul, dose]
  rw [div_mul_cancel₀ _ (ne_of_gt hr)]
  by_cases hc : 0 ≤ g c
  · rw [max_eq_right hc, min_eq_left hc]
    linarith
  · have h := le_of_lt (lt_of_not_ge hc)
    rw [max_eq_left h, min_eq_right h]
    linarith

/-- Among nonnegative movements along the chosen direction, this is
    the smallest coefficient that obeys the linearized active bound. -/
theorem smallest_feasible_dose (g : E →ₗ[ℝ] ℝ) (c r : E) (hr : 0 < g r)
    (b : ℝ) (hb : 0 ≤ b) (hfeasible : g (c - b • r) ≤ 0) :
    dose g c r ≤ b := by
  simp only [map_sub, map_smul, smul_eq_mul] at hfeasible
  apply (div_le_iff₀ hr).2
  exact max_le (mul_nonneg hb hr.le) (by linarith)

end ActiveCorrection

#print axioms ActiveCorrection.relative_effect
#print axioms ActiveCorrection.smallest_feasible_dose

import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace DualViewFisher

/-- Opposite probability movements cancel exactly in a fixed equal mixture. -/
theorem mixture_cancel (p u : ℝ) :
    ((p + u) + (p - u)) / 2 = p := by ring

/-- In the local quadratic metric a positive native weight removes precisely
    the cancellation directions that move the native predictor. -/
theorem dual_zero_iff (u v lambda : ℝ) (hlambda : 0 < lambda) :
    (u + v)^2 / 2 + lambda * (2 * u^2) = 0 ↔ u = 0 ∧ v = 0 := by
  constructor
  · intro h
    have hactive : 0 ≤ (u + v)^2 / 2 := div_nonneg (sq_nonneg _) (by norm_num)
    have hnative : 0 ≤ 2 * u^2 := mul_nonneg (by norm_num) (sq_nonneg _)
    have hz : lambda * (2 * u^2) = 0 := by
      linarith [mul_nonneg hlambda.le hnative]
    have hu : u = 0 := by
      rcases mul_eq_zero.mp hz with hweight | hu2
      · exact False.elim (hlambda.ne' hweight)
      · rcases mul_eq_zero.mp hu2 with h2 | hu2
        · norm_num at h2
        · exact pow_eq_zero hu2
    subst u
    simp at h ⊢
    nlinarith
  · rintro ⟨rfl, rfl⟩
    simp

end DualViewFisher

#print axioms DualViewFisher.mixture_cancel
#print axioms DualViewFisher.dual_zero_iff

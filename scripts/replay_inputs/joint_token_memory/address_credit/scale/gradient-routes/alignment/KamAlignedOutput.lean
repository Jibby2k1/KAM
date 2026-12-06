import Mathlib.Analysis.InnerProductSpace.LinearMap
import Mathlib.Tactic.Linarith

open scoped RealInnerProductSpace

namespace KamAlignedOutput

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
  [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- A matched isometry of the hidden state and output row preserves its score. -/
theorem transport_logit (Q : E →ₗᵢ[ℝ] F) (hidden weight : E) :
    ⟪Q hidden, Q weight⟫ = ⟪hidden, weight⟫ :=
  Q.inner_map_map hidden weight

/-- For a fixed transformed output row, a hidden-state mismatch bounds its
error relative to the donor's logit. -/
theorem residual_logit (Q : E →ₗᵢ[ℝ] F) (donor weight : E) (recipient : F)
    (epsilon : ℝ) (close : ‖recipient - Q donor‖ ≤ epsilon) :
    |⟪recipient, Q weight⟫ - ⟪donor, weight⟫| ≤ epsilon * ‖weight‖ := by
  rw [← Q.inner_map_map donor weight, ← inner_sub_left]
  have h := abs_real_inner_le_norm (recipient - Q donor) (Q weight)
  rw [Q.norm_map] at h
  exact h.trans (mul_le_mul_of_nonneg_right close (norm_nonneg _))

/-- A donor score comparison survives if alignment residual is smaller
than its margin after accounting for the two output row norms. -/
theorem preserves_pair (Q : E →ₗᵢ[ℝ] F) (donor a b : E) (recipient : F)
    (epsilon : ℝ) (close : ‖recipient - Q donor‖ ≤ epsilon)
    (gap : epsilon * (‖a‖ + ‖b‖) < ⟪donor, a⟫ - ⟪donor, b⟫) :
    ⟪recipient, Q b⟫ < ⟪recipient, Q a⟫ := by
  have ha := (abs_le.mp (residual_logit Q donor a recipient epsilon close)).1
  have hb := (abs_le.mp (residual_logit Q donor b recipient epsilon close)).2
  rw [mul_add] at gap
  linarith

/-- A rotated-state transplant and the inverse-rotated output transplant
give the same cross-model score. -/
theorem crossed_transport (Q : E ≃ₗᵢ[ℝ] F) (hidden : E) (weight : F) :
    ⟪Q hidden, weight⟫ = ⟪hidden, Q.symm weight⟫ := by
  simpa using Q.inner_map_map hidden (Q.symm weight)

#print axioms transport_logit
#print axioms residual_logit
#print axioms preserves_pair
#print axioms crossed_transport

end KamAlignedOutput

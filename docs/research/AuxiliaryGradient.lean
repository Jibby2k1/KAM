import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Linarith

/-!
### A sufficient condition for an auxiliary gradient to preserve local descent

The bound assumes a quadratic upper model for the task loss along the proposed
step. It describes an ordinary gradient step in a real inner product space.
-/

namespace KAM.AuxiliaryGradient

open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- The main loss's linearized progress along the combined descent direction. -/
theorem combined_directional_progress (task route : E) (weight : ℝ) :
    ⟪task, task + weight • route⟫_ℝ = ‖task‖ ^ 2 + weight * ⟪task, route⟫_ℝ := by
  rw [inner_add_right, real_inner_smul_right, real_inner_self_eq_norm_sq]

/-- An opposed route gradient can nullify the direction when scaled to the
    negative task gradient. -/
theorem opposing_gradient_can_cancel (task : E) (weight : ℝ) (nonzero : weight ≠ 0) :
    ∃ route : E, task + weight • route = 0 := by
  refine ⟨(-(weight⁻¹)) • task, ?_⟩
  rw [smul_smul, mul_neg, mul_inv_cancel₀ nonzero, neg_smul, one_smul, add_neg_cancel]

/-- The first-order gain must exceed the possible curvature penalty for this step. -/
theorem auxiliary_step_decreases_task (loss : E → ℝ) (x task route : E) (weight rate curvature : ℝ)
    (positive : 0 < rate)
    (model : let d := (-rate) • (task + weight • route)
      loss (x+d) ≤ loss x + ⟪task, d⟫_ℝ + curvature / 2 * ‖d‖ ^ 2)
    (margin : curvature * rate * ‖task + weight • route‖ ^ 2 <
      2 * (‖task‖ ^ 2 + weight * ⟪task, route⟫_ℝ)) :
    loss (x + (-rate) • (task + weight • route)) < loss x := by
  dsimp at model
  rw [real_inner_smul_right, combined_directional_progress, norm_smul, Real.norm_eq_abs,
    abs_neg, abs_of_pos positive] at model
  nlinarith [mul_lt_mul_of_pos_left margin positive]

end KAM.AuxiliaryGradient

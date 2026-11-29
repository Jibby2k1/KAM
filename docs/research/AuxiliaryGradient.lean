import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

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

/-- Remove an opposing component from a proposed auxiliary update. -/
noncomputable def protectDirection (task update : E) : E :=
  if ⟪task, update⟫_ℝ < 0 then update - (⟪task, update⟫_ℝ / ‖task‖ ^ 2) • task else update

theorem compatible_update_unchanged (task update : E) (compatible : 0 ≤ ⟪task, update⟫_ℝ) :
    protectDirection task update = update := by
  simp [protectDirection, not_lt.mpr compatible]

theorem conflicting_update_becomes_orthogonal (task update : E) (conflict : ⟪task, update⟫_ℝ < 0) :
    ⟪task, protectDirection task update⟫_ℝ = 0 := by
  have nonzero : task ≠ 0 := by
    rintro rfl
    simp at conflict
  have square : ‖task‖ ^ 2 ≠ 0 := pow_ne_zero _ (norm_ne_zero_iff.mpr nonzero)
  rw [protectDirection, if_pos conflict, inner_sub_right, real_inner_smul_right, real_inner_self_eq_norm_sq,
    div_mul_cancel₀ _ square, sub_self]

/-- The projection preserves at least the base update's first-order task gain,
    irrespective of how the base and auxiliary directions were proposed. -/
theorem protected_update_preserves_base_progress (task base update : E) (weight : ℝ) (positive : 0 ≤ weight) :
    ⟪task, base⟫_ℝ ≤ ⟪task, base + weight • protectDirection task update⟫_ℝ := by
  have alignment : 0 ≤ ⟪task, protectDirection task update⟫_ℝ := by
    by_cases conflict : ⟪task, update⟫_ℝ < 0
    · simp [conflicting_update_becomes_orthogonal task update conflict]
    · rw [compatible_update_unchanged task update (not_lt.mp conflict)]
      exact not_lt.mp conflict
  rw [inner_add_right, real_inner_smul_right]
  exact le_add_of_nonneg_right (mul_nonneg positive alignment)

/-- Projecting the auxiliary update onto the compatible half-space cannot increase its norm. -/
theorem protected_update_norm_nonincreasing (task update : E) :
    ‖protectDirection task update‖ ≤ ‖update‖ := by
  by_cases conflict : ⟪task, update⟫_ℝ < 0
  · have nonzero : task ≠ 0 := by
      rintro rfl
      simp at conflict
    have square : ‖task‖ ^ 2 ≠ 0 := pow_ne_zero _ (norm_ne_zero_iff.mpr nonzero)
    let c := ⟪task, update⟫_ℝ / ‖task‖ ^ 2
    have c_def : c * ‖task‖ ^ 2 = ⟪task, update⟫_ℝ := div_mul_cancel₀ _ square
    have difference : ‖protectDirection task update‖ ^ 2 = ‖update‖ ^ 2 - (c * ‖task‖) ^ 2 := by
      rw [protectDirection, if_pos conflict]
      change ‖update - c • task‖ ^ 2 = _
      rw [norm_sub_sq_real, real_inner_smul_right, real_inner_comm task update, ← c_def,
        norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
      ring
    nlinarith [norm_nonneg (protectDirection task update), norm_nonneg update, sq_nonneg (c * ‖task‖)]
  · rw [compatible_update_unchanged task update (not_lt.mp conflict)]

end KAM.AuxiliaryGradient

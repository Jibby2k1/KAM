import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Euclidean geometry of preserving one first-order retention constraint. -/

namespace KAM.GuardedUpdateGeometry

open scoped InnerProductSpace

noncomputable section

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

def coefficient (guard update : E) : ℝ :=
  ⟪guard, update⟫_ℝ / ‖guard‖ ^ 2

def tangent (guard update : E) : E :=
  update - coefficient guard update • guard

def equalNormTangent (guard update : E) : E :=
  (‖update‖ / ‖tangent guard update‖) • tangent guard update

theorem tangent_decomposition (guard update : E) :
    update = tangent guard update + coefficient guard update • guard := by
  simp [tangent]

theorem positive_constraint_coefficient (guard update : E) (active : 0 < ⟪guard, update⟫_ℝ) :
    0 < coefficient guard update := by
  have h : guard ≠ 0 := by
    rintro rfl
    simp at active
  exact div_pos active (pow_pos (norm_pos_iff.mpr h) 2)

theorem tangent_orthogonal (guard update : E) (nonzero : guard ≠ 0) :
    ⟪guard, tangent guard update⟫_ℝ = 0 := by
  have denom : ‖guard‖ ^ 2 ≠ 0 := pow_ne_zero 2 (norm_ne_zero_iff.mpr nonzero)
  simp only [tangent, coefficient, inner_sub_right, real_inner_smul_right, real_inner_self_eq_norm_sq]
  rw [div_mul_cancel₀ _ denom, sub_self]

theorem dot_tangent (guard update : E) (nonzero : guard ≠ 0) :
    ⟪update, tangent guard update⟫_ℝ = ‖tangent guard update‖ ^ 2 := by
  nth_rw 1 [tangent_decomposition guard update]
  simp only [inner_add_left, real_inner_smul_left, tangent_orthogonal guard update nonzero,
    mul_zero, add_zero, real_inner_self_eq_norm_sq]

theorem tangent_preserves_norm_of_replacement (guard update : E) (existsTangent : tangent guard update ≠ 0) :
    ‖equalNormTangent guard update‖ = ‖update‖ := by
  unfold equalNormTangent
  rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (div_nonneg (norm_nonneg _) (norm_nonneg _)),
    div_mul_cancel₀ _ (norm_ne_zero_iff.mpr existsTangent)]

theorem normed_tangent_orthogonal (guard update : E) (nonzero : guard ≠ 0) :
    ⟪guard, equalNormTangent guard update⟫_ℝ = 0 := by
  rw [equalNormTangent, real_inner_smul_right, tangent_orthogonal guard update nonzero, mul_zero]

theorem dot_equal_norm_tangent (guard update : E) (nonzero : guard ≠ 0)
    (existsTangent : tangent guard update ≠ 0) :
    ⟪update, equalNormTangent guard update⟫_ℝ = ‖update‖ * ‖tangent guard update‖ := by
  rw [equalNormTangent, real_inner_smul_right, dot_tangent guard update nonzero]
  have hn : ‖tangent guard update‖ ≠ 0 := norm_ne_zero_iff.mpr existsTangent
  field_simp [hn]

theorem equal_norm_tangent_best_inner (guard update candidate : E) (active : 0 < ⟪guard, update⟫_ℝ)
    (feasible : ⟪guard, candidate⟫_ℝ ≤ 0) (matched : ‖candidate‖ = ‖update‖) :
    ⟪update, candidate⟫_ℝ ≤ ‖tangent guard update‖ * ‖update‖ := by
  nth_rw 1 [tangent_decomposition guard update]
  rw [inner_add_left, real_inner_smul_left]
  calc
    _ ≤ ⟪tangent guard update, candidate⟫_ℝ :=
      add_le_of_nonpos_right (mul_nonpos_of_nonneg_of_nonpos (positive_constraint_coefficient _ _ active).le feasible)
    _ ≤ _ := by simpa only [matched] using real_inner_le_norm (tangent guard update) candidate

theorem equal_norm_tangent_nearest (guard update candidate : E)
    (nonzero : guard ≠ 0) (existsTangent : tangent guard update ≠ 0) (active : 0 < ⟪guard, update⟫_ℝ)
    (feasible : ⟪guard, candidate⟫_ℝ ≤ 0) (matched : ‖candidate‖ = ‖update‖) :
    ‖update - equalNormTangent guard update‖ ^ 2 ≤ ‖update - candidate‖ ^ 2 := by
  rw [norm_sub_sq_real, norm_sub_sq_real, matched, tangent_preserves_norm_of_replacement _ _ existsTangent,
    dot_equal_norm_tangent _ _ nonzero existsTangent]
  linarith [equal_norm_tangent_best_inner guard update candidate active feasible matched,
    mul_comm ‖update‖ ‖tangent guard update‖]

theorem equal_norm_tangent_unique (guard update candidate : E) (nonzero : guard ≠ 0)
    (existsTangent : tangent guard update ≠ 0) (active : 0 < ⟪guard, update⟫_ℝ)
    (feasible : ⟪guard, candidate⟫_ℝ ≤ 0) (matched : ‖candidate‖ = ‖update‖)
    (tie : ‖update - equalNormTangent guard update‖ ^ 2 = ‖update - candidate‖ ^ 2) :
    candidate = equalNormTangent guard update := by
  rw [norm_sub_sq_real, norm_sub_sq_real, matched, tangent_preserves_norm_of_replacement _ _ existsTangent,
    dot_equal_norm_tangent _ _ nonzero existsTangent] at tie
  have tangBound := real_inner_le_norm (tangent guard update) candidate
  rw [matched] at tangBound
  have adverse := mul_nonpos_of_nonneg_of_nonpos (positive_constraint_coefficient _ _ active).le feasible
  have decompose :
      ⟪update, candidate⟫_ℝ =
        ⟪tangent guard update, candidate⟫_ℝ + coefficient guard update * ⟪guard, candidate⟫_ℝ := by
    conv_lhs => rw [tangent_decomposition guard update]
    rw [inner_add_left, real_inner_smul_left]
  have attained :
      ⟪tangent guard update, candidate⟫_ℝ = ‖update‖ * ‖tangent guard update‖ := by
    linarith [mul_comm ‖update‖ ‖tangent guard update‖]
  have sameNorm : ‖equalNormTangent guard update‖ = ‖update‖ :=
    tangent_preserves_norm_of_replacement _ _ existsTangent
  have hn : ‖tangent guard update‖ ≠ 0 := norm_ne_zero_iff.mpr existsTangent
  have dot : ⟪equalNormTangent guard update, candidate⟫_ℝ = ‖update‖ ^ 2 := by
    rw [equalNormTangent, real_inner_smul_left, attained]
    field_simp [hn]
  have distance : ‖equalNormTangent guard update - candidate‖ ^ 2 = 0 := by
    rw [norm_sub_sq_real, sameNorm, matched, dot]
    ring
  exact (sub_eq_zero.mp (norm_eq_zero.mp (pow_eq_zero distance))).symm

theorem cosine_to_native (guard update : E) (nonzero : guard ≠ 0)
    (existsTangent : tangent guard update ≠ 0) (updateNonzero : update ≠ 0) :
    ⟪update, equalNormTangent guard update⟫_ℝ /
        (‖update‖ * ‖equalNormTangent guard update‖) = ‖tangent guard update‖ / ‖update‖ := by
  rw [tangent_preserves_norm_of_replacement _ _ existsTangent,
    dot_equal_norm_tangent _ _ nonzero existsTangent]
  have hn : ‖update‖ ≠ 0 := norm_ne_zero_iff.mpr updateNonzero
  field_simp [hn]

theorem matched_norm_and_dot_equal_perturbation (update first second : E)
    (sameNorm : ‖first‖ = ‖second‖) (sameDot : ⟪update, first⟫_ℝ = ⟪update, second⟫_ℝ) :
    ‖update - first‖ ^ 2 = ‖update - second‖ ^ 2 := by
  rw [norm_sub_sq_real, norm_sub_sq_real, sameNorm, sameDot]

/-- The guard's linearized change can vanish while exact loss increases. -/
theorem linearization_still_allows_finite_damage (x : ℝ) (nonzero : x ≠ 0) :
    (0 : ℝ) * x = 0 ∧ 0 < x ^ 2 :=
  ⟨zero_mul x, sq_pos_of_ne_zero nonzero⟩

end

end KAM.GuardedUpdateGeometry

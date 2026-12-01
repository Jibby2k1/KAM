import FixedReadLeastSquares
import Mathlib.Analysis.InnerProductSpace.Projection.FiniteDimensional

/-!
The output of a fixed scalar read drifts only through its component outside
the protected span. Orthogonal projection is assumed to exist, as it does
in finite-dimensional Euclidean parameter space.
-/

noncomputable section

namespace KAM.ProjectedReadDrift

open scoped BigOperators InnerProductSpace
open Submodule
open KAM.FixedReadLeastSquares

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Any read in the protected span retains its exact output or residual. -/
theorem in_span_residual_unchanged (S : Submodule ℝ E) (read w δ : E) (y : ℝ)
    (inSpan : read ∈ S) (safe : δ ∈ Sᗮ) :
    residual read y (w + δ) = residual read y w := by
  simp only [FixedReadLeastSquares.residual, inner_add_right,
    Submodule.inner_right_of_mem_orthogonal inSpan safe, add_zero]

variable (S : Submodule ℝ E) [S.HasOrthogonalProjection]

/-- Only the component of the unseen read outside the protected span
can contribute to its actual drift. -/
theorem outside_span_drift_exact (read w δ : E) (y : ℝ) (safe : δ ∈ Sᗮ) :
    residual read y (w + δ) - residual read y w = ⟪Sᗮ.starProjection read, δ⟫_ℝ := by
  rw [Sᗮ.inner_starProjection_left_eq_right, Sᗮ.starProjection_eq_self_iff.mpr safe]
  simp only [FixedReadLeastSquares.residual, inner_add_right]
  ring

/-- Cauchy--Schwarz bounds drift by uncovered read norm times update norm. -/
theorem outside_span_drift_bound (read w δ : E) (y : ℝ) (safe : δ ∈ Sᗮ) :
    |residual read y (w + δ) - residual read y w| ≤ ‖Sᗮ.starProjection read‖ * ‖δ‖ := by
  rw [outside_span_drift_exact S read w δ y safe]
  exact abs_real_inner_le_norm _ _

/-- The same bound uses the net displacement over all protected updates. -/
theorem finite_protected_displacement_bound {T : Type*} (times : Finset T)
    (δ : T → E) (read w : E) (y : ℝ) (safe : ∀ t ∈ times, δ t ∈ Sᗮ) :
    |residual read y (w + ∑ t ∈ times, δ t) - residual read y w| ≤
      ‖Sᗮ.starProjection read‖ * ‖∑ t ∈ times, δ t‖ := by
  exact outside_span_drift_bound S read w _ y (Submodule.sum_mem _ safe)

def projectedGradientStep (b : E) (z η : ℝ) (w : E) : E :=
  w - (η * residual b z w) • Sᗮ.starProjection b

/-- A projected gradient step couples the uncovered parts of the two reads. -/
theorem projected_step_unseen_drift (read b w : E) (y z η : ℝ) :
    residual read y (projectedGradientStep S b z η w) - residual read y w =
      -(η * residual b z w) * ⟪Sᗮ.starProjection read, Sᗮ.starProjection b⟫_ℝ := by
  have self : Sᗮ.starProjection (Sᗮ.starProjection b) = Sᗮ.starProjection b :=
    Sᗮ.starProjection_eq_self_iff.mpr (Sᗮ.starProjection_apply_mem b)
  simp only [projectedGradientStep, FixedReadLeastSquares.residual, inner_sub_right, real_inner_smul_right]
  rw [Sᗮ.inner_starProjection_left_eq_right, self]
  ring

/-- The projected read's own residual factor uses its uncovered squared norm. -/
theorem projected_step_own_residual (b w : E) (z η : ℝ) :
    residual b z (projectedGradientStep S b z η w) =
      (1 - η * ‖Sᗮ.starProjection b‖ ^ 2) * residual b z w := by
  have drift := projected_step_unseen_drift S b b w z z η
  rw [real_inner_self_eq_norm_sq] at drift
  linarith

/-- The norm-budget bound is sharp over all updates in the orthogonal complement. -/
theorem norm_budget_drift_bound_attained (read w : E) (y ρ : ℝ) (radius : 0 ≤ ρ) :
    ∃ δ ∈ Sᗮ, ‖δ‖ ≤ ρ ∧
      |residual read y (w + δ) - residual read y w| = ‖Sᗮ.starProjection read‖ * ρ := by
  let q := Sᗮ.starProjection read
  have qmem : q ∈ Sᗮ := Sᗮ.starProjection_apply_mem read
  by_cases zero : q = 0
  · refine ⟨0, Submodule.zero_mem _, by simpa using radius, ?_⟩
    change |residual read y (w + 0) - residual read y w| = ‖q‖ * ρ
    simp [zero]
  · have normNonzero : ‖q‖ ≠ 0 := norm_ne_zero_iff.mpr zero
    have scaleNonneg : 0 ≤ ρ / ‖q‖ := div_nonneg radius (norm_nonneg q)
    refine ⟨(ρ / ‖q‖) • q, Submodule.smul_mem _ _ qmem, ?_, ?_⟩
    · rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg scaleNonneg, div_mul_cancel₀ _ normNonzero]
    · rw [outside_span_drift_exact S read w _ y (Submodule.smul_mem _ _ qmem)]
      change |⟪q, (ρ / ‖q‖) • q⟫_ℝ| = ‖q‖ * ρ
      rw [real_inner_smul_right, real_inner_self_eq_norm_sq, abs_of_nonneg (by positivity)]
      rw [pow_two, ← mul_assoc, div_mul_cancel₀ _ normNonzero, mul_comm]

end KAM.ProjectedReadDrift

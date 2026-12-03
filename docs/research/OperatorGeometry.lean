import Mathlib.Analysis.InnerProductSpace.Projection.Submodule
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
## Retained energy under an orthogonal projection

Normalized operators can be viewed as unit vectors in their Frobenius
inner-product space. This result bounds prior energy in a fixed endpoint
subspace using only the prior–endpoint cosine and the endpoint's retained
energy. It applies to any orthogonal projection admitting the Mathlib API.
-/

namespace KAM.OperatorGeometry

open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

private theorem norm_sub_inner_smul_unit (x b : E) (hx : ‖x‖ = 1) (hb : ‖b‖ = 1) :
    ‖x - ⟪x, b⟫ • b‖ = Real.sqrt (1 - ⟪x, b⟫ ^ 2) := by
  have energy : ‖x - ⟪x, b⟫ • b‖ ^ 2 = 1 - ⟪x, b⟫ ^ 2 := by
    rw [norm_sub_sq_real, real_inner_smul_right, norm_smul, hx, hb, Real.norm_eq_abs,
      mul_one, sq_abs]
    ring
  rw [← energy, Real.sqrt_sq (norm_nonneg _)]

/-- Cauchy–Schwarz applied to the residuals orthogonal to the common unit vector. -/
theorem inner_lower_bound_of_common_unit (a b u : E)
    (ha : ‖a‖ = 1) (hb : ‖b‖ = 1) (hu : ‖u‖ = 1) :
    ⟪a, b⟫ * ⟪u, b⟫ - Real.sqrt (1 - ⟪a, b⟫ ^ 2) * Real.sqrt (1 - ⟪u, b⟫ ^ 2) ≤
      ⟪a, u⟫ := by
  let r := a - ⟪a, b⟫ • b
  let s := u - ⟪u, b⟫ • b
  have inner_residual : ⟪r, s⟫ = ⟪a, u⟫ - ⟪a, b⟫ * ⟪u, b⟫ := by
    simp only [r, s, inner_sub_left, inner_sub_right, real_inner_smul_left,
      real_inner_smul_right, real_inner_self_eq_norm_sq, hb]
    rw [real_inner_comm u b]
    ring
  have inequality := (neg_le_abs ⟪r, s⟫).trans (abs_real_inner_le_norm r s)
  rw [inner_residual, norm_sub_inner_smul_unit a b ha hb, norm_sub_inner_smul_unit u b hu hb]
    at inequality
  linarith

/-- If unit operators `a` and `b` have cosine `c` and the endpoint retained
energy is `f`, this lower bound controls the prior's energy in `K`. -/
theorem projection_energy_lower_bound (K : Submodule ℝ E) [K.HasOrthogonalProjection]
    (a b : E) (ha : ‖a‖ = 1) (hb : ‖b‖ = 1) :
    let c := ⟪a, b⟫
    let f := ‖K.starProjection b‖ ^ 2
    (max 0 (c * Real.sqrt f - Real.sqrt (1 - c ^ 2) * Real.sqrt (1 - f))) ^ 2 ≤
      ‖K.starProjection a‖ ^ 2 := by
  dsimp only
  rw [Real.sqrt_sq (norm_nonneg _)]
  apply pow_le_pow_left₀ (le_max_left _ _) ?_ 2
  apply max_le (norm_nonneg _)
  by_cases hz : ‖K.starProjection b‖ = 0
  · rw [hz, mul_zero, zero_sub]
    exact (neg_nonpos.mpr (mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))).trans
      (norm_nonneg _)
  · have hpos : 0 < ‖K.starProjection b‖ := lt_of_le_of_ne (norm_nonneg _) (Ne.symm hz)
    let u := ‖K.starProjection b‖⁻¹ • K.starProjection b
    have projected_twice : K.starProjection (K.starProjection b) = K.starProjection b := by
      exact Submodule.starProjection_eq_self_iff.mpr (K.starProjection_apply_mem b)
    have hu : ‖u‖ = 1 := by
      change ‖‖K.starProjection b‖⁻¹ • K.starProjection b‖ = 1
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hpos), inv_mul_cancel₀ hz]
    have proj_inner : ⟪K.starProjection b, b⟫ = ‖K.starProjection b‖ ^ 2 := by
      calc
        ⟪K.starProjection b, b⟫ = ⟪K.starProjection (K.starProjection b), b⟫ := by
          rw [projected_twice]
        _ = ⟪K.starProjection b, K.starProjection b⟫ :=
          K.inner_starProjection_left_eq_right _ _
        _ = _ := real_inner_self_eq_norm_sq _
    have u_inner_b : ⟪u, b⟫ = ‖K.starProjection b‖ := by
      change ⟪‖K.starProjection b‖⁻¹ • K.starProjection b, b⟫ = _
      rw [real_inner_smul_left, proj_inner, pow_two, ← mul_assoc, inv_mul_cancel₀ hz, one_mul]
    have projection_u : K.starProjection u = u := by
      unfold u
      rw [map_smul, projected_twice]
    have u_inner_a : ⟪a, u⟫ ≤ ‖K.starProjection a‖ := by
      have inequality := real_inner_le_norm (K.starProjection a) u
      rwa [K.inner_starProjection_left_eq_right, projection_u, hu, mul_one] at inequality
    have lower := inner_lower_bound_of_common_unit a b u ha hb hu
    rw [u_inner_b] at lower
    exact lower.trans u_inner_a

/-- Projection energy is insensitive to overall operator sign, so the signed
bound also holds with the absolute cosine in its first term. -/
theorem projection_energy_lower_bound_abs (K : Submodule ℝ E) [K.HasOrthogonalProjection]
    (a b : E) (ha : ‖a‖ = 1) (hb : ‖b‖ = 1) :
    let c := ⟪a, b⟫
    let f := ‖K.starProjection b‖ ^ 2
    (max 0 (|c| * Real.sqrt f - Real.sqrt (1 - c ^ 2) * Real.sqrt (1 - f))) ^ 2 ≤
      ‖K.starProjection a‖ ^ 2 := by
  dsimp only
  by_cases nonneg : 0 ≤ ⟪a, b⟫
  · simpa only [abs_of_nonneg nonneg] using projection_energy_lower_bound K a b ha hb
  · have norm_neg_a : ‖-a‖ = 1 := by simpa only [norm_neg] using ha
    simpa only [abs_of_neg (lt_of_not_ge nonneg), inner_neg_left, map_neg, norm_neg, neg_sq]
      using projection_energy_lower_bound K (-a) b norm_neg_a hb

end KAM.OperatorGeometry

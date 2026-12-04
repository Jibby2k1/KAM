import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Ring

/-!
## Centered, norm-matched tangent interventions

Project a donor contrast to the hyperplane perpendicular to the intact
residual. Issue both signs of a fixed dose in that direction and in an
orthogonal unit tangent control direction. These facts concern vectors
and endpoints in an exact real inner product space.
-/

namespace KAM.CenteredTangent

open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Remove the component of the donor contrast u parallel to r. At a
zero reference this formula is interpreted as the identity. -/
noncomputable def tangent (r u : E) : E :=
  u - (⟪r, u⟫ / ‖r‖ ^ 2) • r

theorem tangent_zero_reference (u : E) : tangent 0 u = u := by
  simp [tangent]

/-- The centered donor direction has zero linear radial component. -/
theorem tangent_orthogonal (r u : E) : ⟪r, tangent r u⟫ = 0 := by
  by_cases hr : r = 0
  · simp [hr]
  · have hsq : ‖r‖ ^ 2 ≠ 0 := pow_ne_zero 2 (norm_ne_zero_iff.mpr hr)
    rw [tangent, inner_sub_right, real_inner_smul_right, real_inner_self_eq_norm_sq,
      div_mul_cancel₀ _ hsq, sub_self]

/-- At a nonzero reference, the projection vanishes exactly for collinear
donor contrasts. Such a donor gives no direction to normalize. -/
theorem tangent_eq_zero_iff_collinear (r u : E) (hr : r ≠ 0) :
    tangent r u = 0 ↔ ∃ a : ℝ, u = a • r := by
  have hsq : ‖r‖ ^ 2 ≠ 0 := pow_ne_zero 2 (norm_ne_zero_iff.mpr hr)
  constructor
  · intro h
    exact ⟨_, sub_eq_zero.mp h⟩
  · rintro ⟨a, rfl⟩
    rw [tangent, real_inner_smul_right, real_inner_self_eq_norm_sq,
      mul_div_cancel_right₀ _ hsq, sub_self]

/-- A nonzero vector can be normalized while retaining zero radial component. -/
theorem normalized_tangent (r t : E) (ht : t ≠ 0) (hover : ⟪r, t⟫ = 0) :
    let v := ‖t‖⁻¹ • t
    ‖v‖ = 1 ∧ ⟪r, v⟫ = 0 := by
  dsimp only
  have positive : 0 < ‖t‖ := norm_pos_iff.mpr ht
  constructor
  · rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr positive),
      inv_mul_cancel₀ positive.ne']
  · rw [real_inner_smul_right, hover, mul_zero]

/-- A sham seed can be projected away from both the radius and evidence
direction. The second projection is again radial-neutral. -/
theorem control_tangent_orthogonal (r v z : E) (h : ⟪r, v⟫ = 0) :
    ⟪r, tangent v (tangent r z)⟫ = 0 ∧ ⟪v, tangent v (tangent r z)⟫ = 0 := by
  constructor
  · rw [tangent, inner_sub_right, real_inner_smul_right, h, mul_zero, sub_zero]
    exact tangent_orthogonal r z
  · exact tangent_orthogonal v (tangent r z)

/-- With a nonzero evidence direction, a sham seed dies exactly when it
lies in the span of the radius and evidence directions. -/
theorem control_tangent_eq_zero_iff_span (r v z : E) (hv : v ≠ 0)
    (h : ⟪r, v⟫ = 0) :
    tangent v (tangent r z) = 0 ↔ ∃ a b : ℝ, z = a • r + b • v := by
  constructor
  · intro hz
    obtain ⟨b, hb⟩ := (tangent_eq_zero_iff_collinear v (tangent r z) hv).mp hz
    let a := ⟪r, z⟫ / ‖r‖ ^ 2
    refine ⟨a, b, ?_⟩
    change z - a • r = b • v at hb
    calc
      z = a • r + (z - a • r) := by abel
      _ = a • r + b • v := by rw [hb]
  · rintro ⟨a, b, rfl⟩
    apply (tangent_eq_zero_iff_collinear _ _ hv).mpr
    refine ⟨b, ?_⟩
    by_cases hr : r = 0
    · simp [hr, tangent_zero_reference]
    · have hsq : ‖r‖ ^ 2 ≠ 0 := pow_ne_zero 2 (norm_ne_zero_iff.mpr hr)
      rw [tangent, inner_add_right, real_inner_smul_right, real_inner_smul_right, h,
        mul_zero, add_zero, real_inner_self_eq_norm_sq, mul_div_cancel_right₀ _ hsq]
      abel

/-- For either signed coefficient, the actual endpoint-minus-reference
displacement has the prescribed dose, zero radial projection, and an
endpoint norm depending only on dose and reference norm. -/
theorem signed_tangent_geometry (r v : E) (unit : ‖v‖ = 1) (orthogonal : ⟪r, v⟫ = 0)
    (dose : ℝ) :
    ‖(r + dose • v) - r‖ = |dose| ∧
      ⟪r, (r + dose • v) - r⟫ = 0 ∧
      ‖r + dose • v‖ ^ 2 = ‖r‖ ^ 2 + dose ^ 2 := by
  have displacement : r + dose • v - r = dose • v := by abel
  have radius : ⟪r, dose • v⟫ = 0 := by
    rw [real_inner_smul_right, orthogonal, mul_zero]
  have length : ‖dose • v‖ = |dose| := by
    rw [norm_smul, Real.norm_eq_abs, unit, mul_one]
  refine ⟨by rw [displacement, length], by rw [displacement, radius], ?_⟩
  rw [norm_add_sq_real, radius, length, sq_abs]
  ring

/-- The evidence and sham displacements are orthogonal. Their four signed
endpoints have identical displacement norms and identical endpoint norms. -/
theorem centered_dose_and_sham_match (r v w : E)
    (hv : ‖v‖ = 1) (hw : ‖w‖ = 1) (rv : ⟪r, v⟫ = 0) (rw : ⟪r, w⟫ = 0)
    (vw : ⟪v, w⟫ = 0) (dose : ℝ) :
    ⟪dose • v, dose • w⟫ = 0 ∧
      ‖(r + dose • v) - r‖ = ‖(r + (-dose) • v) - r‖ ∧
      ‖(r + dose • v) - r‖ = ‖(r + dose • w) - r‖ ∧
      ‖(r + dose • v) - r‖ = ‖(r + (-dose) • w) - r‖ ∧
      ‖r + dose • v‖ = ‖r + (-dose) • v‖ ∧
      ‖r + dose • v‖ = ‖r + dose • w‖ ∧
      ‖r + dose • v‖ = ‖r + (-dose) • w‖ := by
  obtain ⟨dv, _, ev⟩ := signed_tangent_geometry r v hv rv dose
  obtain ⟨dn, _, en⟩ := signed_tangent_geometry r v hv rv (-dose)
  obtain ⟨dw, _, ew⟩ := signed_tangent_geometry r w hw rw dose
  obtain ⟨ds, _, es⟩ := signed_tangent_geometry r w hw rw (-dose)
  have unsquare (x y : E) (hs : ‖x‖ ^ 2 = ‖y‖ ^ 2) : ‖x‖ = ‖y‖ := by
    simpa only [Real.sqrt_sq (norm_nonneg _)] using congrArg Real.sqrt hs
  simp only [abs_neg] at dn ds
  simp only [neg_sq] at en es
  refine ⟨?_, dv.trans dn.symm, dv.trans dw.symm, dv.trans ds.symm,
    unsquare _ _ (ev.trans en.symm), unsquare _ _ (ev.trans ew.symm),
    unsquare _ _ (ev.trans es.symm)⟩
  simp [real_inner_smul_left, real_inner_smul_right, vw]

/-- A centered linear-score contrast cancels its intercept and base-state
contribution exactly. The sham projection under the score need not vanish. -/
theorem centered_affine_score (f : E →ₗ[ℝ] ℝ) (r v : E) (b dose : ℝ) :
    ((b + f (r + dose • v)) - (b + f (r + (-dose) • v))) / 2 =
      dose * f v := by
  simp only [map_add, map_smul, smul_eq_mul]
  ring

/-- Model finite representation error as an arbitrary additive error
in the issued endpoint. Dose error and endpoint norm error are each
bounded by the error norm. Radial leakage has the Cauchy--Schwarz bound. -/
theorem endpoint_error_bounds (r d error : E) (orthogonal : ⟪r, d⟫ = 0) :
    |‖(r + d + error) - r‖ - ‖d‖| ≤ ‖error‖ ∧
    |‖r + d + error‖ - ‖r + d‖| ≤ ‖error‖ ∧
    |⟪r, (r + d + error) - r⟫| ≤ ‖r‖ * ‖error‖ := by
  have displacement : r + d + error - r = d + error := by abel
  have bound (x e : E) : |‖x + e‖ - ‖x‖| ≤ ‖e‖ := by
    have h := abs_norm_sub_norm_le (x + e) x
    rwa [show x + e - x = e by abel] at h
  rw [displacement, inner_add_right, orthogonal, zero_add]
  exact ⟨bound d error, bound (r + d) error, abs_real_inner_le_norm r error⟩

#print axioms tangent_zero_reference
#print axioms tangent_orthogonal
#print axioms tangent_eq_zero_iff_collinear
#print axioms normalized_tangent
#print axioms control_tangent_orthogonal
#print axioms control_tangent_eq_zero_iff_span
#print axioms signed_tangent_geometry
#print axioms centered_dose_and_sham_match
#print axioms centered_affine_score
#print axioms endpoint_error_bounds

end KAM.CenteredTangent

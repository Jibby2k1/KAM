import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

namespace KAM.EqualDisplacement

open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

def tangent (u q : E) : E := q - (⟪u, q⟫_ℝ) • u

theorem tangent_orthogonal (u q : E) (unit : ‖u‖ = 1) : ⟪u, tangent u q⟫_ℝ = 0 := by
  rw [tangent, inner_sub_right, real_inner_smul_right, real_inner_self_eq_norm_mul_norm, unit]
  ring

noncomputable def normalizedTangent (u q : E) : E := (‖tangent u q‖)⁻¹ • tangent u q

theorem normalized_tangent_unit_orthogonal (u q : E) (unit : ‖u‖ = 1)
    (nonzero : tangent u q ≠ 0) : ‖normalizedTangent u q‖ = 1 ∧ ⟪u, normalizedTangent u q⟫_ℝ = 0 := by
  constructor
  · rw [normalizedTangent, norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr (norm_nonneg _))]
    exact inv_mul_cancel₀ (norm_ne_zero_iff.mpr nonzero)
  · rw [normalizedTangent, real_inner_smul_right, tangent_orthogonal u q unit, mul_zero]

theorem unit_orthogonal_squared_embedding (u t : E) (c s : ℝ)
    (unitU : ‖u‖ = 1) (unitT : ‖t‖ = 1) (orth : ⟪u, t⟫_ℝ = 0) :
    ‖c • u + s • t‖^2 = c^2 + s^2 := by
  rw [norm_add_sq_real, real_inner_smul_left, real_inner_smul_right, orth,
    norm_smul, norm_smul, unitU, unitT, mul_one, mul_one,
    Real.norm_eq_abs, Real.norm_eq_abs, sq_abs, sq_abs]
  ring

def placed (r c s : ℝ) (u t : E) : E := r • (c • u + s • t)

theorem norm_and_displacement_squared (u t : E) (r c s : ℝ)
    (unitU : ‖u‖ = 1) (unitT : ‖t‖ = 1) (orth : ⟪u, t⟫_ℝ = 0)
    (trig : c^2 + s^2 = 1) :
    ‖placed r c s u t‖^2 = r^2 ∧
      ‖placed r c s u t - r • u‖^2 = r^2*(2 - 2*c) := by
  have delta : c • u + s • t - u = (c-1) • u + s • t := by
    rw [sub_smul, one_smul]
    abel
  constructor
  · rw [placed, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs,
      unit_orthogonal_squared_embedding u t c s unitU unitT orth, trig, mul_one]
  · rw [placed, ← smul_sub, delta, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs,
      unit_orthogonal_squared_embedding u t (c-1) s unitU unitT orth]
    have xy : (c-1)^2+s^2 = 2-2*c := by nlinarith [trig]
    rw [xy]

noncomputable def e534Placed (r : ℝ) (u t : E) : E :=
  placed r (29/32) (Real.sqrt 183 / 32) u t

theorem e534_sphere_and_chord (u t : E) (r : ℝ)
    (unitU : ‖u‖ = 1) (unitT : ‖t‖ = 1) (orth : ⟪u,t⟫_ℝ = 0) :
    ‖e534Placed r u t‖^2 = r^2 ∧ ‖e534Placed r u t-r • u‖^2 = (3/16)*r^2 := by
  have sqrtEq : (Real.sqrt 183)^2 = (183 : ℝ) := Real.sq_sqrt (by norm_num)
  have trig : (29/32 : ℝ)^2 + (Real.sqrt 183 / 32)^2 = 1 := by
    simp only [div_pow,sqrtEq]
    norm_num
  have h := norm_and_displacement_squared u t r (29/32) (Real.sqrt 183/32)
    unitU unitT orth trig
  constructor
  · exact h.1
  · rw [e534Placed,h.2]
    ring

theorem e534_two_directions_equal_geometry (u t₁ t₂ : E) (r : ℝ)
    (unitU : ‖u‖ = 1) (unitT₁ : ‖t₁‖ = 1) (unitT₂ : ‖t₂‖ = 1)
    (orth₁ : ⟪u,t₁⟫_ℝ = 0) (orth₂ : ⟪u,t₂⟫_ℝ = 0) :
    ‖e534Placed r u t₁‖^2 = ‖e534Placed r u t₂‖^2 ∧
    ‖e534Placed r u t₁-r • u‖^2 = ‖e534Placed r u t₂-r • u‖^2 := by
  have l := e534_sphere_and_chord u t₁ r unitU unitT₁ orth₁
  have r' := e534_sphere_and_chord u t₂ r unitU unitT₂ orth₂
  exact ⟨l.1.trans r'.1.symm,l.2.trans r'.2.symm⟩

end KAM.EqualDisplacement

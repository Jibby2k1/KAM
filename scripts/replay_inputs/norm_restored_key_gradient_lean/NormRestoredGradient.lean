import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.InnerProductSpace.Calculus
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Module
import Mathlib.Tactic.Ring

/-! Directional derivatives of the norm-restoring map used in E229. -/

namespace KAM.NormRestoredGradient

open scoped RealInnerProductSpace
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable def restore (x y : E) : E := (‖x‖ / ‖y‖) • y

noncomputable def unit (y : E) : E := (‖y‖⁻¹ : ℝ) • y

noncomputable def tangent (u v : E) : E := v - ⟪u, v⟫ • u

theorem restored_norm {x y : E} (hy : y ≠ 0) : ‖restore x y‖ = ‖x‖ := by
  have hb : 0 < ‖y‖ := norm_pos_iff.mpr hy
  rw [restore, norm_smul, Real.norm_eq_abs, abs_of_nonneg (div_nonneg (norm_nonneg _) hb.le),
    div_mul_cancel₀ _ hb.ne']

theorem norm_along {f : ℝ → E} {df : E} {t : ℝ}
    (hf : HasDerivAt f df t) (hf0 : f t ≠ 0) :
    HasDerivAt (fun s => ‖f s‖) (⟪f t, df⟫ / ‖f t‖) t := by
  have ha : 0 < ‖f t‖ := norm_pos_iff.mpr hf0
  have hs : ‖f t‖ ^ 2 ≠ 0 := pow_ne_zero _ ha.ne'
  have chain := (Real.hasDerivAt_sqrt hs).comp t hf.norm_sq
  simp only [Function.comp_def, Real.sqrt_sq (norm_nonneg _)] at chain
  convert chain using 1
  field_simp

theorem restored_along {f g : ℝ → E} {df dg : E} {t : ℝ}
    (hf : HasDerivAt f df t) (hg : HasDerivAt g dg t)
    (hf0 : f t ≠ 0) (hg0 : g t ≠ 0) :
    HasDerivAt (fun s => restore (f s) (g s))
      ((⟪f t, df⟫ / ‖f t‖) • unit (g t) +
        (‖f t‖ / ‖g t‖) • tangent (unit (g t)) dg) t := by
  have hb : ‖g t‖ ≠ 0 := norm_ne_zero_iff.mpr hg0
  have hc := ((norm_along hf hf0).div (norm_along hg hg0) hb).smul hg
  simp only [Pi.div_apply] at hc
  convert hc using 1
  simp only [unit, tangent, real_inner_smul_left]
  match_scalars
  <;> field_simp [hb, norm_ne_zero_iff.mpr hf0]
  ring

theorem unit_norm {y : E} (hy : y ≠ 0) : ‖unit y‖ = 1 := by
  have hb : 0 < ‖y‖ := norm_pos_iff.mpr hy
  rw [unit, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hb), inv_mul_cancel₀ hb.ne']

theorem unit_inner_self {y : E} (hy : y ≠ 0) : ⟪unit y, unit y⟫ = 1 := by
  rw [real_inner_self_eq_norm_sq, unit_norm hy, one_pow]

theorem tangent_orthogonal {u v : E} (hu : ⟪u, u⟫ = 1) :
    ⟪u, tangent u v⟫ = 0 := by
  simp [tangent, inner_sub_right, real_inner_smul_right, hu]

theorem radial_contribution {y v : E} (hy : y ≠ 0) (a b : ℝ) :
    ⟪unit y, a • unit y + b • tangent (unit y) v⟫ = a := by
  have hu := unit_inner_self hy
  simp [inner_add_right, real_inner_smul_right, hu, tangent_orthogonal hu]

theorem energy_split {y v : E} (hy : y ≠ 0) (a b : ℝ) :
    ‖a • unit y + b • tangent (unit y) v‖ ^ 2 =
      a ^ 2 + b ^ 2 * ‖tangent (unit y) v‖ ^ 2 := by
  have ht : ⟪unit y, tangent (unit y) v⟫ = 0 := tangent_orthogonal (unit_inner_self hy)
  have ht' : ⟪tangent (unit y) v, unit y⟫ = 0 := by rwa [real_inner_comm]
  calc
    _ = ⟪a • unit y + b • tangent (unit y) v, a • unit y + b • tangent (unit y) v⟫ :=
      (real_inner_self_eq_norm_sq _).symm
    _ = _ := by
      simp only [inner_add_left, inner_add_right, real_inner_smul_left, real_inner_smul_right, ht, ht',
        real_inner_self_eq_norm_sq]
      simp [norm_smul, unit_norm hy, Real.norm_eq_abs, mul_pow, sq_abs]

end KAM.NormRestoredGradient

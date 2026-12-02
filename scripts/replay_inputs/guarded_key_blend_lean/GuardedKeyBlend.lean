import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Module
import Mathlib.Tactic.Ring

/-! Exact parameter-controlled drift for a norm-restored key blend. -/

namespace KAM.GuardedKeyBlend

open scoped RealInnerProductSpace
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable def lerp (t : ℝ) (x y : E) : E := (1 - t) • x + t • y

noncomputable def matchNorm (x z : E) : E := (‖x‖ / ‖z‖) • z

noncomputable def blend (t : ℝ) (x y : E) : E := by
  classical
  exact if lerp t x y = 0 then x else matchNorm x (lerp t x y)

theorem lerp_displacement (t : ℝ) (x y : E) :
    ‖lerp t x y - x‖ = |t| * ‖y - x‖ := by
  have align : lerp t x y - x = t • (y - x) := by unfold lerp; module
  rw [align, norm_smul, Real.norm_eq_abs]

theorem rescale_displacement (x z : E) (hz : z ≠ 0) :
    ‖matchNorm x z - z‖ = |‖x‖ - ‖z‖| := by
  have positive : 0 < ‖z‖ := norm_pos_iff.mpr hz
  have hEq : matchNorm x z - z = (‖x‖ / ‖z‖ - 1) • z := by
    rw [sub_smul, one_smul, matchNorm]
  rw [hEq, norm_smul, Real.norm_eq_abs]
  calc
    _ = |(‖x‖ / ‖z‖ - 1) * ‖z‖| := by rw [abs_mul, abs_of_nonneg positive.le]
    _ = _ := by rw [sub_mul, div_mul_cancel₀ _ positive.ne', one_mul]

theorem restored_length (t : ℝ) (x y : E) : ‖blend t x y‖ = ‖x‖ := by
  unfold blend
  split
  · rfl
  · rename_i hn
    have positive : 0 < ‖lerp t x y‖ := norm_pos_iff.mpr hn
    rw [matchNorm, norm_smul, Real.norm_eq_abs, abs_of_nonneg (div_nonneg (norm_nonneg _) positive.le),
      div_mul_cancel₀ _ positive.ne']

theorem initialized_identity (x y : E) : blend 0 x y = x := by
  simp only [blend, lerp, sub_zero, one_smul, zero_smul, add_zero]
  split
  · rfl
  · rename_i hx
    have hx' : x ≠ 0 := by simpa using hx
    rw [matchNorm, div_self (norm_ne_zero_iff.mpr hx'), one_smul]

theorem blend_displacement (t : ℝ) (x y : E) :
    ‖blend t x y - x‖ ≤ 2 * |t| * ‖y - x‖ := by
  classical
  let z := lerp t x y
  change ‖(if z = 0 then x else matchNorm x z) - x‖ ≤ _
  by_cases hz : z = 0
  · rw [if_pos hz, sub_self, norm_zero]
    exact mul_nonneg (mul_nonneg zero_le_two (abs_nonneg _)) (norm_nonneg _)
  rw [if_neg hz]
  have rev := abs_norm_sub_norm_le x z
  rw [norm_sub_rev x z] at rev
  calc
    _ = ‖(matchNorm x z - z) + (z - x)‖ := by congr 1; abel
    _ ≤ ‖matchNorm x z - z‖ + ‖z - x‖ := norm_add_le _ _
    _ ≤ 2 * ‖z - x‖ := by rw [rescale_displacement x z hz]; linarith
    _ = _ := by rw [show ‖z - x‖ = _ from lerp_displacement t x y]; ring

theorem fixed_query_score_drift (t : ℝ) (q x y : E) :
    |⟪q, blend t x y⟫ - ⟪q, x⟫| ≤ ‖q‖ * (2 * |t| * ‖y - x‖) := by
  rw [← inner_sub_right]
  exact (abs_real_inner_le_norm q (blend t x y - x)).trans
    (mul_le_mul_of_nonneg_left (blend_displacement t x y) (norm_nonneg q))

theorem fixed_query_margin_drift (t : ℝ) (q x₁ x₂ y₁ y₂ : E) :
    |(⟪q, blend t x₁ y₁⟫ - ⟪q, blend t x₂ y₂⟫) - (⟪q, x₁⟫ - ⟪q, x₂⟫)|
      ≤ ‖q‖ * (2 * |t| * (‖y₁ - x₁‖ + ‖y₂ - x₂‖)) := by
  have shift : (⟪q, blend t x₁ y₁⟫ - ⟪q, blend t x₂ y₂⟫) - (⟪q, x₁⟫ - ⟪q, x₂⟫) =
      (⟪q, blend t x₁ y₁⟫ - ⟪q, x₁⟫) - (⟪q, blend t x₂ y₂⟫ - ⟪q, x₂⟫) := by ring
  rw [shift]
  calc
    _ ≤ |⟪q, blend t x₁ y₁⟫ - ⟪q, x₁⟫| + |⟪q, blend t x₂ y₂⟫ - ⟪q, x₂⟫| := abs_sub _ _
    _ ≤ ‖q‖ * (2 * |t| * ‖y₁ - x₁‖) + ‖q‖ * (2 * |t| * ‖y₂ - x₂‖) :=
      add_le_add (fixed_query_score_drift t q x₁ y₁) (fixed_query_score_drift t q x₂ y₂)
    _ = _ := by ring

theorem strict_winner_protected {t : ℝ} {q x₁ x₂ y₁ y₂ : E}
    (margin : ‖q‖ * (2 * |t| * (‖y₁ - x₁‖ + ‖y₂ - x₂‖)) < ⟪q, x₁⟫ - ⟪q, x₂⟫) :
    ⟪q, blend t x₂ y₂⟫ < ⟪q, blend t x₁ y₁⟫ := by
  have drift := (abs_le.mp (fixed_query_margin_drift t q x₁ x₂ y₁ y₂)).1
  linarith

end KAM.GuardedKeyBlend

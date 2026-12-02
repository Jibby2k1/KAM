import NormRestoredGradient
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Module
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Exact geometric bounds for the E360 cross-gradient edit. -/

namespace KAM.BoundedCrossRestoration

open scoped RealInnerProductSpace

noncomputable section

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable def strength (g v : E) : ℝ := by
  classical
  exact if v = 0 then 1 else min 1 (‖g‖ / (2 * ‖v‖))

def edit (g v : E) : E := strength g v • v

def plus (g v : E) : E := g + edit g v

def minus (g v : E) : E := g - edit g v

def radialScale (g direction : E) : ℝ := ‖g‖ / ‖direction‖

def restoredPlus (g v : E) : E := KAM.NormRestoredGradient.restore g (plus g v)

def restoredMinus (g v : E) : E := KAM.NormRestoredGradient.restore g (minus g v)

omit [InnerProductSpace ℝ E] in
theorem strength_at_zero_cross (g : E) : strength g (0 : E) = 1 := by
  classical
  simp [strength]

omit [InnerProductSpace ℝ E] in
theorem strength_bounds (g v : E) : 0 ≤ strength g v ∧ strength g v ≤ 1 := by
  classical
  by_cases zero : v = 0
  · subst v
    rw [strength_at_zero_cross]
    norm_num
  · rw [strength, if_neg zero]
    exact ⟨le_min zero_le_one (div_nonneg (norm_nonneg _) (mul_nonneg (by norm_num) (norm_nonneg _))),
      min_le_left _ _⟩

omit [InnerProductSpace ℝ E] in
theorem strength_positive {g v : E} (reference : g ≠ 0) : 0 < strength g v := by
  classical
  by_cases zero : v = 0
  · subst v
    rw [strength_at_zero_cross]
    norm_num
  · rw [strength, if_neg zero]
    exact lt_min zero_lt_one (div_pos (norm_pos_iff.mpr reference)
      (mul_pos (by norm_num) (norm_pos_iff.mpr zero)))

theorem edit_norm_at_most_half (g v : E) : ‖edit g v‖ ≤ ‖g‖ / 2 := by
  classical
  by_cases zero : v = 0
  · subst v
    simpa [edit] using (div_nonneg (norm_nonneg g) (by norm_num : (0:ℝ) ≤ 2))
  · have positive : 0 < 2 * ‖v‖ := mul_pos (by norm_num) (norm_pos_iff.mpr zero)
    have cap : strength g v ≤ ‖g‖ / (2 * ‖v‖) := by
      rw [strength, if_neg zero]
      exact min_le_right _ _
    have scaled := (le_div_iff₀ positive).mp cap
    rw [edit, norm_smul, Real.norm_eq_abs, abs_of_nonneg (strength_bounds g v).1]
    nlinarith only [scaled]

/-- The two pre-restoration directions are in the same exact radial bracket. -/
theorem endpoints_norm_bracket (g v : E) :
    (‖g‖/2 ≤ ‖plus g v‖ ∧ ‖plus g v‖ ≤ 3*‖g‖/2) ∧
    (‖g‖/2 ≤ ‖minus g v‖ ∧ ‖minus g v‖ ≤ 3*‖g‖/2) := by
  have moved := edit_norm_at_most_half g v
  have abovePlus := norm_add_le g (edit g v)
  have aboveMinus := norm_sub_le g (edit g v)
  have belowPlus : ‖g‖ ≤ ‖g + edit g v‖ + ‖edit g v‖ := by
    simpa only [add_sub_cancel_right] using norm_sub_le (g + edit g v) (edit g v)
  have belowMinus : ‖g‖ ≤ ‖g - edit g v‖ + ‖edit g v‖ := by
    simpa only [sub_add_cancel] using norm_add_le (g - edit g v) (edit g v)
  unfold plus minus
  exact ⟨⟨by linarith only [moved, belowPlus], by linarith only [moved, abovePlus]⟩,
    ⟨by linarith only [moved, belowMinus], by linarith only [moved, aboveMinus]⟩⟩

theorem endpoints_nonzero {g v : E} (reference : g ≠ 0) : plus g v ≠ 0 ∧ minus g v ≠ 0 := by
  have pos := norm_pos_iff.mpr reference
  have bounds := endpoints_norm_bracket g v
  exact ⟨norm_pos_iff.mp (by linarith [bounds.1.1]),
    norm_pos_iff.mp (by linarith [bounds.2.1])⟩

private theorem ratio_bracket (r n : ℝ) (positive : 0 < r) (low : r/2 ≤ n) (high : n ≤ 3*r/2) :
    2/3 ≤ r/n ∧ r/n ≤ 2 := by
  have den : 0 < n := by linarith
  constructor
  · exact (le_div_iff₀ den).mpr (by linarith)
  · exact (div_le_iff₀ den).mpr (by linarith)

theorem radial_scales_bracket {g v : E} (reference : g ≠ 0) :
    (2/3 ≤ radialScale g (plus g v) ∧ radialScale g (plus g v) ≤ 2) ∧
    (2/3 ≤ radialScale g (minus g v) ∧ radialScale g (minus g v) ≤ 2) := by
  have pos := norm_pos_iff.mpr reference
  have bounds := endpoints_norm_bracket g v
  exact ⟨ratio_bracket _ _ pos bounds.1.1 bounds.1.2,
    ratio_bracket _ _ pos bounds.2.1 bounds.2.2⟩

/-- Reuse the previously verified radial map for exact restored norms. -/
theorem restored_both_norms {g v : E} (reference : g ≠ 0) :
    ‖restoredPlus g v‖ = ‖g‖ ∧ ‖restoredMinus g v‖ = ‖g‖ := by
  have nonzero := endpoints_nonzero (v := v) reference
  exact ⟨KAM.NormRestoredGradient.restored_norm nonzero.1, KAM.NormRestoredGradient.restored_norm nonzero.2⟩

omit [InnerProductSpace ℝ E] in
theorem strength_neg_cross (g v : E) : strength g (-v) = strength g v := by
  classical
  simp [strength]

theorem plus_neg_is_minus (g v : E) : plus g (-v) = minus g v := by
  simp [plus, minus, edit, strength_neg_cross, sub_eq_add_neg]

theorem minus_neg_is_plus (g v : E) : minus g (-v) = plus g v := by
  simp [plus, minus, edit, strength_neg_cross, sub_eq_add_neg]

omit [InnerProductSpace ℝ E] in
private theorem strength_self {g : E} (reference : g ≠ 0) : strength g g = 1/2 := by
  classical
  have nonzero : ‖g‖ ≠ 0 := norm_ne_zero_iff.mpr reference
  have ratio : ‖g‖ / (2 * ‖g‖) = 1/2 := by field_simp
  rw [strength, if_neg reference, ratio, min_eq_right (by norm_num)]

private theorem plus_self {g : E} (reference : g ≠ 0) : plus g g = (3/2:ℝ) • g := by
  unfold plus edit
  rw [strength_self reference]
  module

private theorem minus_self {g : E} (reference : g ≠ 0) : minus g g = (1/2:ℝ) • g := by
  unfold minus edit
  rw [strength_self reference]
  module

/-- The upper and lower norm bounds are jointly attained by a parallel cross input. -/
theorem parallel_sharp_norms {g : E} (reference : g ≠ 0) :
    ‖plus g g‖ = 3*‖g‖/2 ∧ ‖minus g g‖ = ‖g‖/2 := by
  rw [plus_self reference, minus_self reference]
  simp only [norm_smul, Real.norm_eq_abs, abs_of_nonneg (by norm_num : 0 ≤ (3/2:ℝ)),
    abs_of_nonneg (by norm_num : 0 ≤ (1/2:ℝ))]
  constructor <;> ring

/-- The antiparallel cross input attains the same endpoints in reverse order. -/
theorem antiparallel_sharp_norms {g : E} (reference : g ≠ 0) :
    ‖plus g (-g)‖ = ‖g‖/2 ∧ ‖minus g (-g)‖ = 3*‖g‖/2 := by
  rw [plus_neg_is_minus, minus_neg_is_plus]
  exact (parallel_sharp_norms reference).symm

theorem parallel_sharp_scales {g : E} (reference : g ≠ 0) :
    radialScale g (plus g g) = 2/3 ∧ radialScale g (minus g g) = 2 := by
  have nz : ‖g‖ ≠ 0 := norm_ne_zero_iff.mpr reference
  have h := parallel_sharp_norms reference
  unfold radialScale
  rw [h.1, h.2]
  constructor <;> field_simp

theorem antiparallel_sharp_scales {g : E} (reference : g ≠ 0) :
    radialScale g (plus g (-g)) = 2 ∧ radialScale g (minus g (-g)) = 2/3 := by
  rw [plus_neg_is_minus, minus_neg_is_plus]
  exact (parallel_sharp_scales reference).symm

private theorem restore_positive_ray {g : E} (reference : g ≠ 0) (t : ℝ) (positive : 0 < t) :
    KAM.NormRestoredGradient.restore g (t • g) = g := by
  have nz : ‖g‖ ≠ 0 := norm_ne_zero_iff.mpr reference
  unfold KAM.NormRestoredGradient.restore
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos positive, smul_smul]
  have one : ‖g‖ / (t * ‖g‖) * t = 1 := by field_simp
  rw [one, one_smul]

/-- Collinear edits stay on the same positive ray, so restoring the norm
returns the original vector in both arms. -/
theorem collinear_restores_both_to_original {g v : E} (reference : g ≠ 0)
    (collinear : ∃ t : ℝ, v = t • g) :
    restoredPlus g v = g ∧ restoredMinus g v = g := by
  obtain ⟨t, rfl⟩ := collinear
  let a := strength g (t • g) * t
  have editEq : edit g (t • g) = a • g := by
    simp [a, edit, smul_smul]
  have range := edit_norm_at_most_half g (t • g)
  rw [editEq, norm_smul, Real.norm_eq_abs] at range
  have pos : 0 < ‖g‖ := norm_pos_iff.mpr reference
  have b : |a| ≤ 1/2 := by
    apply (mul_le_mul_iff_left₀ pos).mp
    linarith only [range]
  obtain ⟨lo, hi⟩ := abs_le.mp b
  have up : 0 < 1 + a := by linarith
  have dn : 0 < 1 - a := by linarith
  have p : plus g (t • g) = (1 + a) • g := by unfold plus; rw [editEq]; module
  have m : minus g (t • g) = (1 - a) • g := by unfold minus; rw [editEq]; module
  unfold restoredPlus restoredMinus
  rw [p, m]
  exact ⟨restore_positive_ray reference _ up, restore_positive_ray reference _ dn⟩

/-- With a positive reference, the two restored edits coincide exactly in
the collinear case. This includes the zero cross gradient. -/
theorem restored_endpoints_coincide_iff_collinear {g v : E} (reference : g ≠ 0) :
    restoredPlus g v = restoredMinus g v ↔ ∃ t : ℝ, v = t • g := by
  constructor
  · intro eq
    let s := radialScale g (plus g v)
    let t := radialScale g (minus g v)
    let a := strength g v
    change s • (g + a • v) = t • (g - a • v) at eq
    have row := radial_scales_bracket (v := v) reference
    have hs : 0 < s := by
      have h : 2/3 ≤ s := row.1.1
      linarith
    have ht : 0 < t := by
      have h : 2/3 ≤ t := row.2.1
      linarith
    have ha : 0 < a := strength_positive (v := v) reference
    have good : (s+t)*a ≠ 0 := ne_of_gt (mul_pos (add_pos hs ht) ha)
    have linear : ((s+t)*a) • v = (t-s) • g := by
      calc
        _ = (s • (g + a • v) - t • (g - a • v)) + (t-s) • g := by module
        _ = _ := by rw [eq, sub_self, zero_add]
    refine ⟨(t-s)/((s+t)*a), ?_⟩
    calc
      v = (((s+t)*a)⁻¹ : ℝ) • (((s+t)*a) • v) := by rw [smul_smul, inv_mul_cancel₀ good, one_smul]
      _ = _ := by rw [linear, smul_smul]; rw [div_eq_mul_inv, mul_comm]
  · intro collinear
    exact (collinear_restores_both_to_original reference collinear).1.trans
      (collinear_restores_both_to_original reference collinear).2.symm


theorem orthogonal_endpoints_equal_norm (g v : E) (orthogonal : ⟪g, v⟫ = 0) :
    ‖plus g v‖ = ‖minus g v‖ := by
  have shift : ⟪g, edit g v⟫ = 0 := by simp [edit, real_inner_smul_right, orthogonal]
  apply (pow_left_inj₀ (norm_nonneg _) (norm_nonneg _) (by norm_num : (2:ℕ) ≠ 0)).mp
  unfold plus minus
  rw [norm_add_pow_two_real, norm_sub_pow_two_real, shift]
  ring

/-- Orthogonal edits use the same scale. Their restored distance is twice
the actual capped edit distance multiplied by that shared positive scale. -/
theorem orthogonal_restored_distance {g v : E} (reference : g ≠ 0) (orthogonal : ⟪g, v⟫ = 0) :
    ‖restoredPlus g v - restoredMinus g v‖ =
      2 * radialScale g (plus g v) * strength g v * ‖v‖ := by
  let q := radialScale g (plus g v)
  have common : radialScale g (minus g v) = q := by
    unfold q radialScale
    rw [orthogonal_endpoints_equal_norm g v orthogonal]
  have qLower : 2/3 ≤ q := (radial_scales_bracket (v := v) reference).1.1
  have qNonneg : 0 ≤ q := by linarith
  change ‖q • plus g v - radialScale g (minus g v) • minus g v‖ = _
  rw [common]
  have difference : q • plus g v - q • minus g v = (2*q) • edit g v := by
    unfold plus minus
    module
  rw [difference, norm_smul, Real.norm_eq_abs,
    abs_of_nonneg (mul_nonneg (by norm_num) qNonneg)]
  rw [edit, norm_smul, Real.norm_eq_abs, abs_of_nonneg (strength_bounds g v).1]
  change 2 * q * (strength g v * ‖v‖) = 2 * q * strength g v * ‖v‖
  ring

theorem orthogonal_nonzero_edit_separates {g v : E} (reference : g ≠ 0) (cross : v ≠ 0)
    (orthogonal : ⟪g, v⟫ = 0) : 0 < ‖restoredPlus g v - restoredMinus g v‖ := by
  rw [orthogonal_restored_distance reference orthogonal]
  have qLower := (radial_scales_bracket (v := v) reference).1.1
  have qPositive : 0 < radialScale g (plus g v) := by linarith
  exact mul_pos (mul_pos (mul_pos (by norm_num) qPositive) (strength_positive reference))
    (norm_pos_iff.mpr cross)

end

end KAM.BoundedCrossRestoration

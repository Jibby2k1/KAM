import Mathlib.Analysis.Normed.Module.Basic
import Mathlib.Algebra.Order.Group.MinMax
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity

/-!
### Exact query/key normalization and the epsilon floor

These results control normalized vectors in real arithmetic. They apply before
pairwise scoring and require no assumptions about how the vectors were produced.
-/

namespace KAM.NormalizationStability

variable {V : Type*} [SeminormedAddCommGroup V] [NormedSpace ℝ V]

noncomputable def sphere (x : V) : V := ‖x‖⁻¹ • x

noncomputable def clipped (epsilon : ℝ) (x : V) : V := (max epsilon ‖x‖)⁻¹ • x

/-- Split direction change from the change in the normalization denominator. -/
theorem denominator_stability (x y : V) (a b : ℝ) (ha : 0 < a) (hb : 0 < b) (hy : ‖y‖ ≤ b) :
    ‖a⁻¹ • x - b⁻¹ • y‖ ≤ (‖x-y‖ + |a-b|) / a := by
  have split : a⁻¹ • x - b⁻¹ • y = a⁻¹ • (x-y) + (a⁻¹-b⁻¹) • y := by
    rw [smul_sub, sub_smul]
    abel
  have ratio : |a⁻¹-b⁻¹| * b = |a-b| / a := by
    rw [← abs_of_nonneg hb.le, ← abs_mul]
    have factors : (a⁻¹-b⁻¹) * b = (b-a)/a := by
      field_simp [ha.ne', hb.ne']
    rw [abs_of_nonneg hb.le, factors, abs_div, abs_of_pos ha, abs_sub_comm]
  rw [split]
  calc
    _ ≤ ‖a⁻¹ • (x-y)‖ + ‖(a⁻¹-b⁻¹) • y‖ := norm_add_le _ _
    _ ≤ a⁻¹ * ‖x-y‖ + |a⁻¹-b⁻¹| * b := by
      simp only [norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr ha.le)]
      exact add_le_add_left (mul_le_mul_of_nonneg_left hy (abs_nonneg _)) _
    _ = _ := by rw [ratio]; field_simp [ha.ne']

/-- Exact sphere normalization amplifies a perturbation by at most twice the inverse original norm. -/
theorem sphere_stability (x y : V) (hx : 0 < ‖x‖) (hy : 0 < ‖y‖) :
    ‖sphere x - sphere y‖ ≤ 2 * ‖x-y‖ / ‖x‖ := by
  unfold sphere
  refine (denominator_stability x y ‖x‖ ‖y‖ hx hy le_rfl).trans ?_
  apply div_le_div_of_nonneg_right _ hx.le
  linarith [abs_norm_sub_norm_le x y]

/-- Positive rescaling before exact normalization leaves the vector unchanged. -/
theorem sphere_positive_scale (x : V) (r : ℝ) (hr : 0 < r) (hx : 0 < ‖x‖) :
    sphere (r • x) = sphere x := by
  unfold sphere
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos hr, smul_smul]
  congr 1
  field_simp [hr.ne', hx.ne']

/-- Opposite inputs can be arbitrarily close to zero and remain distance two after normalization. -/
theorem near_zero_opposite (epsilon : ℝ) (positive : 0 < epsilon) :
    ‖sphere epsilon - sphere (-epsilon)‖ = 2 ∧ ‖epsilon - (-epsilon)‖ = 2 * epsilon := by
  have left : sphere epsilon = 1 := by
    simp [sphere, Real.norm_eq_abs, abs_of_pos positive, positive.ne']
  have right : sphere (-epsilon) = -1 := by
    simp [sphere, Real.norm_eq_abs, abs_of_pos positive, positive.ne']
  rw [left, right]
  constructor
  · norm_num [Real.norm_eq_abs]
  · rw [Real.norm_eq_abs, abs_of_nonneg (by linarith)]
    ring

/-- Clipping the denominator gives a uniform perturbation bound even at zero. -/
theorem clipped_stability (epsilon : ℝ) (positive : 0 < epsilon) (x y : V) :
    ‖clipped epsilon x - clipped epsilon y‖ ≤ 2 * ‖x-y‖ / epsilon := by
  let a := max epsilon ‖x‖
  let b := max epsilon ‖y‖
  have ha : 0 < a := positive.trans_le (le_max_left _ _)
  have hb : 0 < b := positive.trans_le (le_max_left _ _)
  have hdiff : |a-b| ≤ ‖x-y‖ := by
    dsimp [a, b]
    rw [max_comm epsilon ‖x‖, max_comm epsilon ‖y‖]
    exact (abs_max_sub_max_le_abs ‖x‖ ‖y‖ epsilon).trans (abs_norm_sub_norm_le x y)
  unfold clipped
  calc
    _ ≤ (‖x-y‖ + |a-b|) / a := denominator_stability x y a b ha hb (le_max_right _ _)
    _ ≤ 2 * ‖x-y‖ / a := by
      apply div_le_div_of_nonneg_right _ ha.le
      linarith
    _ ≤ _ := div_le_div_of_nonneg_left (by positivity) positive (le_max_left _ _)

/-- The clipped vector is subunit below epsilon and exactly unit above it. -/
theorem clipped_norm (epsilon : ℝ) (positive : 0 < epsilon) (x : V) :
    ‖clipped epsilon x‖ = min 1 (‖x‖ / epsilon) := by
  unfold clipped
  have hd : 0 ≤ max epsilon ‖x‖ := positive.le.trans (le_max_left _ _)
  rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr hd), mul_comm, ← div_eq_mul_inv]
  rcases le_total ‖x‖ epsilon with h | h
  · rw [max_eq_left h, min_eq_right ((div_le_one positive).mpr h)]
  · have hx : 0 < ‖x‖ := positive.trans_le h
    rw [max_eq_right h, div_self hx.ne', min_eq_left ((le_div_iff₀ positive).mpr (by simpa using h))]

end KAM.NormalizationStability

import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity

open scoped BigOperators

namespace KAM.SiLUBinding

noncomputable def silu (t : ℝ) : ℝ := t / (1 + Real.exp (-t))

noncomputable def interaction (t : ℝ) : ℝ := silu t + silu (-t)

theorem interaction_even (t : ℝ) : interaction (-t) = interaction t := by
  simp [interaction, add_comm]

theorem interaction_zero : interaction 0 = 0 := by
  simp [interaction, silu]

theorem interaction_pos (t : ℝ) (positive : 0 < t) : 0 < interaction t := by
  have smaller : 1 + Real.exp (-t) < 1 + Real.exp t :=
    add_lt_add_left (Real.exp_lt_exp.mpr (by linarith)) 1
  have div_lt := div_lt_div_of_pos_left positive (by positivity : 0 < 1 + Real.exp (-t)) smaller
  unfold interaction silu
  rw [neg_neg, neg_div]
  linarith

theorem interaction_formula (t : ℝ) :
    interaction t = t * ((Real.exp t - 1) / (Real.exp t + 1)) := by
  have h : 0 < Real.exp t := Real.exp_pos t
  have a : Real.exp t + 1 ≠ 0 := (by positivity : 0 < Real.exp t + 1).ne'
  have b : 1 + (Real.exp t)⁻¹ ≠ 0 := (by positivity : 0 < 1 + (Real.exp t)⁻¹).ne'
  unfold interaction silu
  rw [neg_neg, Real.exp_neg]
  field_simp [h.ne', a, b]
  ring

theorem interaction_of_abs (t : ℝ) : interaction |t| = interaction t := by
  by_cases h : 0 ≤ t
  · rw [abs_of_nonneg h]
  · rw [abs_of_neg (lt_of_not_ge h), interaction_even]

theorem interaction_strict_of_nonneg {a b : ℝ} (ha : 0 ≤ a) (hab : a < b) :
    interaction a < interaction b := by
  have hb : 0 < b := ha.trans_lt hab
  have e := Real.exp_lt_exp.mpr hab
  have ratio : (Real.exp a - 1) / (Real.exp a + 1) < (Real.exp b - 1) / (Real.exp b + 1) := by
    apply (div_lt_div_iff₀ (by positivity) (by positivity)).mpr
    nlinarith
  have b_pos : 0 < (Real.exp b - 1) / (Real.exp b + 1) := by
    have he := Real.one_lt_exp_iff.mpr hb
    exact div_pos (by linarith) (by positivity)
  rw [interaction_formula, interaction_formula]
  exact (mul_le_mul_of_nonneg_left ratio.le ha).trans_lt (mul_lt_mul_of_pos_right hab b_pos)

/-- The additive representation is sufficient for a two-unit SiLU query map. -/
noncomputable def score (x y : ℝ) : ℝ :=
  interaction (x + y) - interaction 2 / 2

/-- This explicit pair of SiLU activations separates all four additive views. -/
theorem two_unit_silu_checkerboard :
    0 < score 1 1 ∧ 0 < score (-1) (-1) ∧ score 1 (-1) < 0 ∧ score (-1) 1 < 0 := by
  have h := interaction_pos 2 (by norm_num)
  unfold score
  norm_num [interaction_even, interaction_zero]
  linarith

/-- With opposite fixed keys, the two-unit query gives a strict ranking in every view. -/
theorem silu_two_key_strict :
    0 < score 1 1 * 1 - score 1 1 * (-1) ∧
    0 < score (-1) (-1) * 1 - score (-1) (-1) * (-1) ∧
    0 < score 1 (-1) * (-1) - score 1 (-1) * 1 ∧
    0 < score (-1) 1 * (-1) - score (-1) 1 * 1 := by
  obtain ⟨a, b, c, d⟩ := two_unit_silu_checkerboard
  norm_num
  exact ⟨by linarith, by linarith, by linarith, by linarith⟩

/-- A bias-free four-unit query map evaluates two opposite pairs of SiLU activations. -/
noncomputable def biasFreeScore (x y : ℝ) : ℝ :=
  interaction (x + y) - interaction (x - y)

/-- The bias-free score tracks the interaction on every real input magnitude. -/
theorem bias_free_silu_same_sign (x y : ℝ) (binding : 0 < x * y) : 0 < biasFreeScore x y := by
  have hab : |x - y| < |x + y| := sq_lt_sq.mp (by nlinarith)
  have h := interaction_strict_of_nonneg (abs_nonneg (x - y)) hab
  rw [interaction_of_abs, interaction_of_abs] at h
  exact sub_pos.mpr h

theorem bias_free_silu_opposite_sign (x y : ℝ) (binding : x * y < 0) : biasFreeScore x y < 0 := by
  have hab : |x + y| < |x - y| := sq_lt_sq.mp (by nlinarith)
  have h := interaction_strict_of_nonneg (abs_nonneg (x + y)) hab
  rw [interaction_of_abs, interaction_of_abs] at h
  exact sub_neg.mpr h

theorem bias_free_silu_zero (x y : ℝ) (binding : x * y = 0) : biasFreeScore x y = 0 := by
  rcases mul_eq_zero.mp binding with h | h
  · simp [biasFreeScore, h, interaction_even]
  · simp [biasFreeScore, h]

/-- Project any real score onto the component odd in both cue coordinates. -/
noncomputable def interactionProjection (f : ℝ → ℝ → ℝ) (x y : ℝ) : ℝ :=
  (f x y + f (-x) (-y) - f (-x) y - f x (-y)) / 4

theorem projected_neg_left (f : ℝ → ℝ → ℝ) (x y : ℝ) :
    interactionProjection f (-x) y = -interactionProjection f x y := by
  simp only [interactionProjection, neg_neg]
  ring

theorem projected_neg_right (f : ℝ → ℝ → ℝ) (x y : ℝ) :
    interactionProjection f x (-y) = -interactionProjection f x y := by
  simp only [interactionProjection, neg_neg]
  ring

theorem interaction_projection_idempotent (f : ℝ → ℝ → ℝ) (x y : ℝ) :
    interactionProjection (interactionProjection f) x y = interactionProjection f x y := by
  simp only [interactionProjection, neg_neg]
  ring

theorem interaction_projection_removes_univariate_terms (u v : ℝ → ℝ) (c x y : ℝ) :
    interactionProjection (fun a b => u a + v b + c) x y = 0 := by
  unfold interactionProjection
  ring

theorem interaction_projection_keeps_bilinear (weight x y : ℝ) :
    interactionProjection (fun a b => weight * a * b) x y = weight * x * y := by
  unfold interactionProjection
  ring

/-- A projected shallow network can fold the four sign evaluations into one wider layer. -/
theorem project_sum_of_hidden_units {Unit : Type*} (units : Finset Unit)
    (activation : ℝ → ℝ) (wx wy out : Unit → ℝ) (bias x y : ℝ) :
    interactionProjection
        (fun a b => bias + ∑ u ∈ units, out u * activation (wx u * a + wy u * b)) x y =
      ∑ u ∈ units, out u / 4 *
        (activation (wx u * x + wy u * y) + activation (wx u * (-x) + wy u * (-y)) -
          activation (wx u * (-x) + wy u * y) - activation (wx u * x + wy u * (-y))) := by
  have factor (f : Unit → ℝ) : (∑ u ∈ units, f u / 4) = (∑ u ∈ units, f u) / 4 := by
    simp only [div_eq_mul_inv, Finset.sum_mul]
  simp only [interactionProjection, div_mul_eq_mul_div, factor, mul_sub, mul_add,
    Finset.sum_sub_distrib, Finset.sum_add_distrib]
  ring

end KAM.SiLUBinding

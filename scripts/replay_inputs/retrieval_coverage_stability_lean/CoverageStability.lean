import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.Normed.Operator.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace KAM.CoverageStability

open scoped InnerProductSpace BigOperators

variable {E ι : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

def gain (A : E →L[ℝ] E) (x : E) : ℝ := ⟪x, A x⟫_ℝ

theorem gain_difference_identity (A : E →L[ℝ] E) (x y : E) :
    gain A x - gain A y = ⟪x - y, A x⟫_ℝ + ⟪y, A (x - y)⟫_ℝ := by
  unfold gain
  rw [map_sub, inner_sub_left, inner_sub_right]
  ring

theorem gain_difference_abs (A : E →L[ℝ] E) (x y : E) :
    |gain A x - gain A y| ≤ ‖A‖ * (‖x‖ + ‖y‖) * ‖x - y‖ := by
  rw [gain_difference_identity]
  calc
    _ ≤ |⟪x - y, A x⟫_ℝ| + |⟪y, A (x - y)⟫_ℝ| := abs_add_le _ _
    _ ≤ ‖x - y‖ * ‖A x‖ + ‖y‖ * ‖A (x - y)‖ := by
      exact add_le_add (abs_real_inner_le_norm _ _) (abs_real_inner_le_norm _ _)
    _ ≤ ‖x - y‖ * (‖A‖ * ‖x‖) + ‖y‖ * (‖A‖ * ‖x - y‖) := by
      exact add_le_add (mul_le_mul_of_nonneg_left (A.le_opNorm x) (norm_nonneg _))
        (mul_le_mul_of_nonneg_left (A.le_opNorm (x - y)) (norm_nonneg _))
    _ = _ := by ring

theorem gain_difference_on_ball (A : E →L[ℝ] E) (x y : E) (R : ℝ)
    (hx : ‖x‖ ≤ R) (hy : ‖y‖ ≤ R) :
    |gain A x - gain A y| ≤ (2 * ‖A‖ * R) * ‖x - y‖ := by
  have together : ‖x‖ + ‖y‖ ≤ 2 * R := by linarith
  calc
    _ ≤ ‖A‖ * (‖x‖ + ‖y‖) * ‖x - y‖ := gain_difference_abs A x y
    _ ≤ ‖A‖ * (2 * R) * ‖x - y‖ :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left together (norm_nonneg _)) (norm_nonneg _)
    _ = _ := by ring

theorem gain_difference_weighted_coupling (coupling : Finset ι) (weight : ι → ℝ)
    (A : E →L[ℝ] E) (reference audit : ι → E) (R : ℝ)
    (nonnegative : ∀ i ∈ coupling, 0 ≤ weight i)
    (reference_bound : ∀ i ∈ coupling, ‖reference i‖ ≤ R)
    (audit_bound : ∀ i ∈ coupling, ‖audit i‖ ≤ R) :
    |(∑ i ∈ coupling, weight i * gain A (reference i)) -
        ∑ i ∈ coupling, weight i * gain A (audit i)| ≤
      (2 * ‖A‖ * R) * ∑ i ∈ coupling, weight i * ‖reference i - audit i‖ := by
  rw [← Finset.sum_sub_distrib]
  calc
    _ ≤ ∑ i ∈ coupling, |weight i * gain A (reference i) - weight i * gain A (audit i)| :=
      Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i ∈ coupling, weight i * ((2 * ‖A‖ * R) * ‖reference i - audit i‖) := by
      refine Finset.sum_le_sum fun i hi => ?_
      rw [← mul_sub, abs_mul, abs_of_nonneg (nonnegative i hi)]
      exact mul_le_mul_of_nonneg_left (gain_difference_on_ball A (reference i) (audit i) R
        (reference_bound i hi) (audit_bound i hi)) (nonnegative i hi)
    _ = _ := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i _
      ring

theorem audit_gain_lower (reference audit distance L : ℝ)
    (stability : |reference - audit| ≤ L * distance) : reference - L * distance ≤ audit := by
  have upper := (abs_le.mp stability).2
  linarith

theorem residual_operator_comparison (A B : E →L[ℝ] E) (x : E) :
    gain A x - gain B x = gain (A - B) x := by
  simp only [gain, ContinuousLinearMap.sub_apply, inner_sub_right]

theorem unit_ball_constant_approached (epsilon : ℝ) (positive : 0 < epsilon) (atMost : epsilon ≤ 1) :
    |(1 : ℝ)^2 - (1 - epsilon)^2| = epsilon * (2 - epsilon) := by
  rw [abs_of_nonneg]
  · ring
  · nlinarith [mul_nonneg (le_of_lt positive) (show 0 ≤ 2 - epsilon by linarith)]

end KAM.CoverageStability

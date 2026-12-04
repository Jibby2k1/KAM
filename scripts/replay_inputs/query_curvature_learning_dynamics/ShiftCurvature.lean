import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

namespace KAM.ShiftCurvature

noncomputable def residue (a : ℝ) : ℝ := a * Real.tanh (a / 2)

noncomputable def contrast (z p q : ℝ) : ℝ :=
  (residue (z + p + q) - residue (z + p - q) -
    residue (z - p + q) + residue (z - p - q)) / 4

theorem tanh_exponential (x : ℝ) :
    Real.tanh x = (Real.exp (2 * x) - 1) / (Real.exp (2 * x) + 1) := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq,
      show 2 * x = x + x by ring, Real.exp_add, Real.exp_neg]
  have h : Real.exp x ≠ 0 := ne_of_gt (Real.exp_pos x)
  field_simp

theorem tanh_increasing : StrictMono Real.tanh := by
  intro a b hab
  rw [tanh_exponential, tanh_exponential]
  have h : Real.exp (2 * a) < Real.exp (2 * b) := Real.exp_lt_exp.mpr (by linarith)
  apply (div_lt_div_iff₀ (by positivity) (by positivity)).2
  nlinarith

theorem residue_even (a : ℝ) : residue (-a) = residue a := by
  unfold residue
  rw [show -a / 2 = -(a / 2) by ring, Real.tanh_neg]
  ring

theorem residue_strictMono_nonnegative : StrictMonoOn residue (Set.Ici 0) := by
  intro a ha b _ hab
  have a_nonnegative : 0 ≤ a := ha
  have b_positive : 0 < b := a_nonnegative.trans_lt hab
  have tanh_a_le_b : Real.tanh (a / 2) ≤ Real.tanh (b / 2) :=
    (tanh_increasing (show a / 2 < b / 2 by linarith)).le
  have tanh_b_positive : 0 < Real.tanh (b / 2) := by
    simpa using tanh_increasing (show 0 < b / 2 by linarith)
  unfold residue
  exact (mul_le_mul_of_nonneg_left tanh_a_le_b a_nonnegative).trans_lt
    (mul_lt_mul_of_pos_right hab tanh_b_positive)

theorem contrast_zero (p q : ℝ) :
    contrast 0 p q = (residue (p + q) - residue (p - q)) / 2 := by
  unfold contrast
  simp only [zero_add, zero_sub]
  rw [show -p + q = -(p - q) by ring, show -p - q = -(p + q) by ring]
  rw [residue_even, residue_even]
  ring

theorem residue_abs (x : ℝ) : residue |x| = residue x := by
  by_cases h : 0 ≤ x
  · rw [abs_of_nonneg h]
  · rw [abs_of_neg (lt_of_not_ge h), residue_even]

theorem contrast_zero_sign_of_positive (p q : ℝ) (h : 0 < p * q) :
    0 < contrast 0 p q := by
  rw [contrast_zero]
  have h_abs : |p - q| < |p + q| := by
    by_contra! h_reverse
    have h_mul := mul_nonneg (sub_nonneg.mpr h_reverse)
      (add_nonneg (abs_nonneg (p - q)) (abs_nonneg (p + q)))
    nlinarith [sq_abs (p - q), sq_abs (p + q)]
  have h_residue := residue_strictMono_nonnegative (abs_nonneg (p - q)) (abs_nonneg (p + q)) h_abs
  rw [residue_abs, residue_abs] at h_residue
  linarith

theorem contrast_zero_sign_of_negative (p q : ℝ) (h : p * q < 0) :
    contrast 0 p q < 0 := by
  have h_reflected : 0 < p * (-q) := by linarith [mul_neg p q]
  have h_pos := contrast_zero_sign_of_positive p (-q) h_reflected
  rw [contrast_zero, show p + -q = p - q by ring, show p - -q = p + q by ring] at h_pos
  rw [contrast_zero]
  linarith

theorem contrast_zero_normalized_positive (p q : ℝ) (h : p * q ≠ 0) :
    0 < contrast 0 p q / (p * q) := by
  rcases lt_or_gt_of_ne h with hlt | hgt
  · exact div_pos_of_neg_of_neg (contrast_zero_sign_of_negative p q hlt) hlt
  · exact div_pos (contrast_zero_sign_of_positive p q hgt) hgt

end KAM.ShiftCurvature

#print axioms KAM.ShiftCurvature.tanh_exponential
#print axioms KAM.ShiftCurvature.tanh_increasing
#print axioms KAM.ShiftCurvature.residue_even
#print axioms KAM.ShiftCurvature.residue_strictMono_nonnegative
#print axioms KAM.ShiftCurvature.contrast_zero
#print axioms KAM.ShiftCurvature.residue_abs
#print axioms KAM.ShiftCurvature.contrast_zero_sign_of_positive
#print axioms KAM.ShiftCurvature.contrast_zero_sign_of_negative
#print axioms KAM.ShiftCurvature.contrast_zero_normalized_positive

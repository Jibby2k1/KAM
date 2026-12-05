import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace ScoreGeometry

noncomputable def silu (x : ℝ) : ℝ :=
  x / (1 + Real.exp (-x))

theorem affine_score_shift_independent_of_base (a b x y delta : ℝ) :
    (a * (x + delta) + b) - (a * x + b) =
      (a * (y + delta) + b) - (a * y + b) := by
  ring

theorem silu_even_defect {x : ℝ} (positive : 0 < x) :
    0 < silu x + silu (-x) := by
  have h₁ : 0 < 1 + Real.exp x := by linarith [Real.exp_pos x]
  have h₂ : 0 < 1 + Real.exp (-x) := by linarith [Real.exp_pos (-x)]
  have less : Real.exp (-x) < Real.exp x :=
    Real.exp_lt_exp.mpr (by linarith)
  have ordered : x / (1 + Real.exp x) < x / (1 + Real.exp (-x)) := by
    apply (div_lt_div_iff₀ h₁ h₂).2
    exact mul_lt_mul_of_pos_left (by linarith) positive
  simp only [silu, neg_neg, neg_div]
  linarith

theorem affine_cannot_match_silu_at_three_points {x : ℝ} (positive : 0 < x) (a b : ℝ) :
    ¬ (b = silu 0 ∧ a * x + b = silu x ∧ a * (-x) + b = silu (-x)) := by
  rintro ⟨center, right, left⟩
  have b_zero : b = 0 := by simpa [silu] using center
  have complementary : (a * x + b) + (a * (-x) + b) = 0 := by rw [b_zero]; ring
  rw [right, left] at complementary
  exact (ne_of_gt (silu_even_defect positive)) complementary

end ScoreGeometry

#print axioms ScoreGeometry.affine_score_shift_independent_of_base
#print axioms ScoreGeometry.silu_even_defect
#print axioms ScoreGeometry.affine_cannot_match_silu_at_three_points

import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith

namespace CopyLogitCalibration

noncomputable def probability (z : ℝ) : ℝ := 1 / (1 + Real.exp (-z))

noncomputable def hitLoss (z : ℝ) : ℝ := -Real.log (probability z)

noncomputable def missLoss (z : ℝ) : ℝ := hitLoss (-z)

theorem probability_positive (z : ℝ) : 0 < probability z :=
  div_pos zero_lt_one (add_pos zero_lt_one (Real.exp_pos _))

theorem probability_strictMono : StrictMono probability := by
  intro x y h
  unfold probability
  exact one_div_lt_one_div_of_lt (add_pos zero_lt_one (Real.exp_pos _))
    (add_lt_add_left (Real.exp_lt_exp.mpr (neg_lt_neg h)) _)

theorem hitLoss_strictAnti : StrictAnti hitLoss := by
  intro x y h
  exact neg_lt_neg (Real.log_lt_log (probability_positive x) (probability_strictMono h))

theorem missLoss_strictMono : StrictMono missLoss := by
  intro x y h
  exact hitLoss_strictAnti (neg_lt_neg h)

/-- A common intercept cannot strictly improve both strata, even at
different starting logits. Features can give distinct context offsets. -/
theorem no_common_strict_gain (x y b : ℝ) :
    ¬ (hitLoss (x + b) < hitLoss x ∧ missLoss (y + b) < missLoss y) := by
  rintro ⟨hit, miss⟩
  by_cases hb : 0 ≤ b
  · have h : y ≤ y + b := by linarith
    exact (not_lt_of_ge (missLoss_strictMono.monotone h)) miss
  · have h : x + b ≤ x := by linarith
    exact (not_lt_of_ge (hitLoss_strictAnti.antitone h)) hit

end CopyLogitCalibration

#print axioms CopyLogitCalibration.no_common_strict_gain

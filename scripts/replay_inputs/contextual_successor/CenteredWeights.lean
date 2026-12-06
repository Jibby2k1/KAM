import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Tactic.FieldSimp

open scoped BigOperators

namespace CenteredWeights

variable {ι : Type} [Fintype ι]

noncomputable def total (w s : ι → ℝ) : ℝ :=
  ∑ i, w i * Real.exp (s i)

noncomputable def tilt (w s : ι → ℝ) (i : ι) : ℝ :=
  w i * Real.exp (s i) / total w s

theorem total_shift (w s : ι → ℝ) (c : ℝ) :
    total w (fun i => s i + c) = total w s * Real.exp c := by
  unfold total
  rw [Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro i _
  rw [Real.exp_add, mul_assoc]

/-- Any common score shift leaves all normalized record weights identical. -/
theorem tilt_shift (w s : ι → ℝ) (c : ℝ) (i : ι) (h : total w s ≠ 0) :
    tilt w (fun j => s j + c) i = tilt w s i := by
  unfold tilt
  rw [total_shift, Real.exp_add]
  field_simp [(Real.exp_pos c).ne']

/-- Reweighting preserves the original odds multiplied by the residual odds. -/
theorem pair_odds_identity (w s : ι → ℝ) (i j : ι) :
    (tilt w s i) * w j = (tilt w s j) * w i * Real.exp (s i - s j) := by
  unfold tilt
  rw [Real.exp_sub]
  have hj : Real.exp (s j) ≠ 0 := (Real.exp_pos _).ne'
  by_cases h : total w s = 0
  · simp [h]
  · field_simp

end CenteredWeights

#print axioms CenteredWeights.total_shift
#print axioms CenteredWeights.tilt_shift
#print axioms CenteredWeights.pair_odds_identity

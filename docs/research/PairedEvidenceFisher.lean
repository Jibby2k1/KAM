import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

namespace PairedEvidenceFisher

theorem posterior_score_gap (w left right : ℝ) :
    let mean := w * left + (1 - w) * right
    w * left ^ 2 + (1 - w) * right ^ 2 - mean ^ 2 =
      w * (1 - w) * (left - right) ^ 2 := by
  dsimp
  ring

theorem posterior_score_gap_nonneg (w left right : ℝ)
    (hw : 0 ≤ w) (h1 : w ≤ 1) :
    (w * left ^ 2 + (1 - w) * right ^ 2) -
      (w * left + (1 - w) * right) ^ 2 ≥ 0 := by
  rw [posterior_score_gap]
  exact mul_nonneg (mul_nonneg hw (sub_nonneg.mpr h1)) (sq_nonneg _)

/-- At identical balanced Bernoulli predictions, `a` and `b` are the
    directional derivatives of their respective probabilities. -/
theorem balanced_pair (a b : ℝ) :
    let joint := (4 * a ^ 2 + 4 * b ^ 2) / 2
    let marginal := (a + b) ^ 2
    joint - marginal = (a - b) ^ 2 := by
  dsimp
  ring

end PairedEvidenceFisher

#print axioms PairedEvidenceFisher.posterior_score_gap
#print axioms PairedEvidenceFisher.posterior_score_gap_nonneg
#print axioms PairedEvidenceFisher.balanced_pair

import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Ring

open Finset
open scoped BigOperators

namespace PredictiveWriteInformation

variable {V : Type*} [Fintype V]

noncomputable def crossEntropy (truth prediction : V → ℝ) : ℝ :=
  ∑ v, truth v * (-Real.log (prediction v))

noncomputable def logRatioCost (truth prediction : V → ℝ) : ℝ :=
  ∑ v, truth v * (Real.log (truth v) - Real.log (prediction v))

/-- Pointwise in a context and an evidence code, the fitted log-loss gain
is the true log-score gain plus the change in the approximation errors.
Taking the population expectation gives the conditional information identity. -/
theorem gain_with_approximation_errors (truth prior fitPrior fitEvidence : V → ℝ) :
    crossEntropy truth fitPrior - crossEntropy truth fitEvidence =
      (crossEntropy truth prior - crossEntropy truth truth) +
        (logRatioCost truth fitPrior - logRatioCost truth prior) -
        logRatioCost truth fitEvidence := by
  unfold crossEntropy logRatioCost
  simp only [← sum_sub_distrib, ← sum_add_distrib]
  apply sum_congr rfl
  intro v _
  ring

noncomputable def weightedMean (p u : V → ℝ) : ℝ := ∑ v, p v * u v

noncomputable def fisherEnergy (p u : V → ℝ) : ℝ :=
  ∑ v, p v * (u v - weightedMean p u)^2

/-- The categorical Fisher energy is nonnegative under nonnegative weights. -/
theorem fisher_nonnegative (p u : V → ℝ) (hp : ∀ v, 0 ≤ p v) :
    0 ≤ fisherEnergy p u :=
  sum_nonneg fun v _ => mul_nonneg (hp v) (sq_nonneg _)

/-- The variance form ignores an arbitrary constant added to every logit direction. -/
theorem fisher_shift_invariant (p u : V → ℝ) (c : ℝ) (hn : ∑ v, p v = 1) :
    fisherEnergy p (fun v => u v + c) = fisherEnergy p u := by
  have h : weightedMean p (fun v => u v + c) = weightedMean p u + c := by
    unfold weightedMean
    simp_rw [mul_add, sum_add_distrib, ← sum_mul, hn, one_mul]
  unfold fisherEnergy
  rw [h]
  apply sum_congr rfl
  intro v _
  dsimp only
  ring

end PredictiveWriteInformation

#print axioms PredictiveWriteInformation.gain_with_approximation_errors
#print axioms PredictiveWriteInformation.fisher_nonnegative
#print axioms PredictiveWriteInformation.fisher_shift_invariant

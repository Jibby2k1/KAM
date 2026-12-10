import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace RankBallSupport

/-- Nonnegative multipliers turn adjacent score-order constraints into
an upper bound on the contribution removed from the objective. -/
theorem linear_dual_upper {ι : Type*} (indices : Finset ι)
    (change limit multiplier : ι → ℝ) (objective budget : ℝ)
    (feasible : ∀ i ∈ indices, change i ≤ limit i)
    (nonnegative : ∀ i ∈ indices, 0 ≤ multiplier i)
    (residual : objective - (∑ i ∈ indices, multiplier i * change i) ≤ budget) :
    objective ≤ budget + ∑ i ∈ indices, multiplier i * limit i := by
  have penalty : (∑ i ∈ indices, multiplier i * change i) ≤
      ∑ i ∈ indices, multiplier i * limit i := by
    apply Finset.sum_le_sum
    intro i member
    exact mul_le_mul_of_nonneg_left (feasible i member) (nonnegative i member)
  linarith

end RankBallSupport

#print axioms RankBallSupport.linear_dual_upper

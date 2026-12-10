import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace CenteredWriteRemainder

/-- A mean-zero score tilt has softmax normalizer at least one. -/
theorem normalizer_ge_one {ι : Type*} (indices : Finset ι) (p d : ι → ℝ)
    (hp : ∀ i ∈ indices, 0 ≤ p i) (mass : ∑ i ∈ indices, p i = 1)
    (centered : ∑ i ∈ indices, p i * d i = 0) :
    1 ≤ ∑ i ∈ indices, p i * Real.exp (d i) := by
  calc
    1 = ∑ i ∈ indices, p i * (1 + d i) := by
      simp only [mul_add, mul_one, Finset.sum_add_distrib, mass, centered, add_zero]
    _ ≤ ∑ i ∈ indices, p i * Real.exp (d i) := by
      apply Finset.sum_le_sum
      intro i member
      exact mul_le_mul_of_nonneg_left (by simpa [add_comm] using Real.add_one_le_exp (d i))
        (hp i member)

/-- Negative centered payoffs cannot increase the exponential remainder. -/
theorem payoff_remainder_le (payoff d cap : ℝ)
    (upper : Real.exp d - 1 - d ≤ cap) :
    payoff * (Real.exp d - 1 - d) ≤ max payoff 0 * cap := by
  have nonnegative : 0 ≤ Real.exp d - 1 - d := by
    have := Real.add_one_le_exp d
    linarith
  calc
    payoff * (Real.exp d - 1 - d) ≤ max payoff 0 * (Real.exp d - 1 - d) :=
      mul_le_mul_of_nonneg_right (le_max_left _ _) nonnegative
    _ ≤ max payoff 0 * cap := mul_le_mul_of_nonneg_left upper (le_max_right _ _)

/-- A positive numerator budget carries through a normalizer at least one. -/
theorem divide_le_budget (num den budget : ℝ)
    (hden : 1 ≤ den) (hbudget : 0 ≤ budget) (hnum : num ≤ budget) :
    num / den ≤ budget := by
  apply (div_le_iff₀ (by linarith : 0 < den)).2
  exact hnum.trans (by simpa using mul_le_mul_of_nonneg_left hden hbudget)

end CenteredWriteRemainder

#print axioms CenteredWriteRemainder.normalizer_ge_one
#print axioms CenteredWriteRemainder.payoff_remainder_le
#print axioms CenteredWriteRemainder.divide_le_budget

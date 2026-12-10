import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.DecoderBasisMomentum

variable {I : Type*} [Fintype I]

/-- Each row of a linear change of basis commutes with a scalar momentum update. -/
theorem changeBasisMomentum (q momentum gradient : I → ℝ) (beta : ℝ) :
    (∑ i, q i * (beta * momentum i + gradient i)) =
        beta * (∑ i, q i * momentum i) + ∑ i, q i * gradient i := by
  rw [Finset.mul_sum]
  simp_rw [mul_add, Finset.sum_add_distrib]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- The read update commutes with the same basis change when the step
size (including any clipping multiplier) is a shared scalar. -/
theorem changeBasisStep (q read momentum : I → ℝ) (step : ℝ) :
    (∑ i, q i * (read i - step * momentum i)) =
        (∑ i, q i * read i) - step * (∑ i, q i * momentum i) := by
  rw [Finset.mul_sum]
  simp_rw [mul_sub, Finset.sum_sub_distrib]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  ring

end KAM.DecoderBasisMomentum

#print axioms KAM.DecoderBasisMomentum.changeBasisMomentum
#print axioms KAM.DecoderBasisMomentum.changeBasisStep

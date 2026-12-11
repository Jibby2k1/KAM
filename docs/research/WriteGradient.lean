import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace WriteGradient

/-- The first variation of a linear evidence write is the contraction
of the weight change with the empirical residual-gradient/evidence
cross moment. The actual gradients may come through an arbitrary
differentiable frozen recipient. -/
theorem cross_moment {I J K : Type*} (positions : Finset I)
    (output : Finset J) (features : Finset K)
    (residualGradient : I → J → ℝ) (evidence : I → K → ℝ)
    (step : J → K → ℝ) :
    (∑ i ∈ positions, ∑ j ∈ output,
      residualGradient i j * ∑ k ∈ features, step j k * evidence i k) =
    ∑ j ∈ output, ∑ k ∈ features,
      step j k * ∑ i ∈ positions, residualGradient i j * evidence i k := by
  simp only [Finset.mul_sum]
  calc
    _ = ∑ j ∈ output, ∑ i ∈ positions, ∑ k ∈ features,
      residualGradient i j * (step j k * evidence i k) :=
        Finset.sum_comm
    _ = ∑ j ∈ output, ∑ k ∈ features, ∑ i ∈ positions,
      residualGradient i j * (step j k * evidence i k) := by
        apply Finset.sum_congr rfl
        intro j _
        exact Finset.sum_comm
    _ = _ := by
      apply Finset.sum_congr rfl
      intro j _
      apply Finset.sum_congr rfl
      intro k _
      apply Finset.sum_congr rfl
      intro i _
      ring

end WriteGradient

#print axioms WriteGradient.cross_moment

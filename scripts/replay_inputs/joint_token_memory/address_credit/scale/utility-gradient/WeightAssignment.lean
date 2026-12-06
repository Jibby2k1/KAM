import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace WeightAssignment

/-- Squared gain under an independent, uniform assignment of a fixed multiset of weights. -/
theorem shuffled_squared_norm_total {I : Type*} (rows : Finset I)
    (weightSq rowNormSq : I → ℝ) :
    (∑ i ∈ rows, ∑ j ∈ rows, weightSq j * rowNormSq i) =
      (∑ j ∈ rows, weightSq j) * (∑ i ∈ rows, rowNormSq i) := by
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [Finset.sum_mul]

/-- The difference between paired weighted norm and shuffled expectation is a centered sum. -/
theorem covariance_decomposition {I : Type*} (rows : Finset I)
    (weightSq rowNormSq : I → ℝ) (meanWeight meanNorm : ℝ)
    (hw : (∑ i ∈ rows, weightSq i) = (rows.card : ℝ) * meanWeight)
    (hn : (∑ i ∈ rows, rowNormSq i) = (rows.card : ℝ) * meanNorm) :
    (∑ i ∈ rows, weightSq i * rowNormSq i) -
        (rows.card : ℝ) * meanWeight * meanNorm =
      (∑ i ∈ rows, (weightSq i - meanWeight) * (rowNormSq i - meanNorm)) := by
  have expand :
      (∑ i ∈ rows, (weightSq i - meanWeight) * (rowNormSq i - meanNorm)) =
      (∑ i ∈ rows, (((weightSq i * rowNormSq i - weightSq i * meanNorm) -
        meanWeight * rowNormSq i) + meanWeight * meanNorm)) := by
    apply Finset.sum_congr rfl
    intro i _
    ring
  rw [expand, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_sub_distrib,
    ← Finset.sum_mul, ← Finset.mul_sum, hw, hn, Finset.sum_const, nsmul_eq_mul]
  ring

end WeightAssignment

#print axioms WeightAssignment.shuffled_squared_norm_total
#print axioms WeightAssignment.covariance_decomposition

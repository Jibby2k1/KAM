import Mathlib.Data.Real.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.MergeEqualKeys

/-- Identical-score records contribute their multiplicity times the
common unnormalized weight. Using the mean value preserves each
coordinate of the original softmax numerator and the denominator. -/
theorem merge_same_score (weight count valueSum otherValue otherMass : ℝ)
    (nonzeroCount : count ≠ 0) :
    (otherValue + (count * weight) * (valueSum / count)) /
        (otherMass + count * weight) =
      (otherValue + weight * valueSum) / (otherMass + count * weight) := by
  have h : (count * weight) * (valueSum / count) = weight * valueSum := by
    field_simp [nonzeroCount]
  rw [h]

/-- The logarithm of multiplicity is the exact added logit for
a cluster of identical-score records. -/
theorem multiplicity_logit (score count : ℝ) (positiveCount : 0 < count) :
    Real.exp (score + Real.log count) = count * Real.exp score := by
  rw [Real.exp_add, Real.exp_log positiveCount, mul_comm]

theorem centered_value_error {ι : Type*} (records : Finset ι)
    (weight value : ι → ℝ) (referenceWeight mean : ℝ)
    (centered : ∑ i ∈ records, (value i - mean) = 0) :
    (∑ i ∈ records, weight i * value i) -
        (∑ i ∈ records, weight i) * mean =
      ∑ i ∈ records, (weight i - referenceWeight) * (value i - mean) := by
  calc
    _ = ∑ i ∈ records, weight i * (value i - mean) := by
      simp only [mul_sub, Finset.sum_sub_distrib, Finset.sum_mul]
    _ = (∑ i ∈ records, (weight i - referenceWeight) * (value i - mean)) +
        referenceWeight * (∑ i ∈ records, (value i - mean)) := by
      rw [Finset.mul_sum, ← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ = _ := by simp [centered]

end KAM.MergeEqualKeys

#print axioms KAM.MergeEqualKeys.merge_same_score
#print axioms KAM.MergeEqualKeys.multiplicity_logit

#print axioms KAM.MergeEqualKeys.centered_value_error

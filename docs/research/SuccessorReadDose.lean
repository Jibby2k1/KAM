import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace KAM.SuccessorReadDose

/-- For a fixed set of target probability ratios, a nonnegative loss
slope at zero certifies that no positive constant mixture dose lowers
aggregate NLL. Application requires every mixture factor to be positive. -/
theorem noPositiveConstantGain {I : Type*} (targets : Finset I)
    (ratio : I → ℝ) (dose : ℝ) (nonnegDose : 0 ≤ dose)
    (positiveMix : ∀ i ∈ targets, 0 < 1 + dose * (ratio i - 1))
    (nonnegSlope : 0 ≤ ∑ i ∈ targets, (1 - ratio i)) :
    0 ≤ ∑ i ∈ targets, -Real.log (1 + dose * (ratio i - 1)) := by
  have pointwise (i) (hi : i ∈ targets) :
      dose * (1 - ratio i) ≤ -Real.log (1 + dose * (ratio i - 1)) := by
    linarith [Real.log_le_sub_one_of_pos (positiveMix i hi), mul_sub dose (ratio i) 1,
      mul_sub dose 1 (ratio i)]
  have bound := Finset.sum_le_sum pointwise
  rw [← Finset.mul_sum] at bound
  exact (mul_nonneg nonnegDose nonnegSlope).trans bound

end KAM.SuccessorReadDose

#print axioms KAM.SuccessorReadDose.noPositiveConstantGain

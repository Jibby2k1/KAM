import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace CopyCalibrationShift

/-- Changing the true event rate changes the loss difference of a fixed
logit update by exactly the rate shift times its logit displacement.
The log normalizer is common to both labeled populations. -/
theorem event_rate_shift (normalizer : ℝ → ℝ) (z d p q : ℝ) :
    ((normalizer (z+d)-q*(z+d))-(normalizer z-q*z)) -
      ((normalizer (z+d)-p*(z+d))-(normalizer z-p*z)) = (p-q)*d := by
  ring

/-- An exact standardization decomposition for finite cells. It does
not assert that the features fully identify the source effect. -/
theorem composition_and_within {G : Type*}
    (cells : Finset G) (weightOld weightNew gainOld gainNew : G → ℝ) :
    (∑ i ∈ cells, weightNew i * gainNew i) - (∑ i ∈ cells, weightOld i * gainOld i) =
      (∑ i ∈ cells, (weightNew i - weightOld i) * gainOld i) +
      (∑ i ∈ cells, weightNew i * (gainNew i - gainOld i)) := by
  rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

end CopyCalibrationShift

#print axioms CopyCalibrationShift.event_rate_shift
#print axioms CopyCalibrationShift.composition_and_within

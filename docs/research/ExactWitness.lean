import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

namespace KAM.ExactWitness

/-- Replacing one weighted record changes the normalized read by the
difference of its centered contributions divided by the new mass. -/
theorem replaced_read_delta (oldMass addedWeight removedWeight readValue addedValue removedValue : ℝ)
    (nonzeroNewMass : oldMass + addedWeight - removedWeight ≠ 0) :
    (oldMass * readValue + addedWeight * addedValue - removedWeight * removedValue) /
        (oldMass + addedWeight - removedWeight) - readValue =
      (addedWeight * (addedValue - readValue) - removedWeight * (removedValue - readValue)) /
        (oldMass + addedWeight - removedWeight) := by
  field_simp [nonzeroNewMass]
  ring

/-- One exact witness and a disjoint residual mean preserve the
old value sum. Each coordinate obeys the same identity. -/
theorem split_value_sum (oldSum witness remainingCount : ℝ)
    (nonzeroRemaining : remainingCount ≠ 0) :
    witness + remainingCount * ((oldSum - witness) / remainingCount) = oldSum := by
  field_simp [nonzeroRemaining]
  ring

end KAM.ExactWitness

#print axioms KAM.ExactWitness.replaced_read_delta
#print axioms KAM.ExactWitness.split_value_sum

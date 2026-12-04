import Mathlib.Data.Finset.Card
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

namespace KAM.SelectedCloneCeiling

open Function

/-- The occupied score classes form a coarsening of the occupied physical
payload classes whenever the selected score factors through the payload. -/
theorem score_classes_le_payload_classes {I P R : Type*} [DecidableEq P] [DecidableEq R]
    (support : Finset I) (payload : I → P) (scoring : P → R) :
    (support.image (scoring ∘ payload)).card ≤ (support.image payload).card := by
  rw [← Finset.image_image]
  exact Finset.card_image_le

/-- The observed equal-score redundancy is an upper bound on redundant
selected payload slots. This counts slots beyond the first in each class. -/
theorem clone_redundancy_le_score_redundancy {I P R : Type*} [DecidableEq P] [DecidableEq R]
    (support : Finset I) (payload : I → P) (scoring : P → R) :
    support.card - (support.image payload).card ≤
      support.card - (support.image (scoring ∘ payload)).card :=
  Nat.sub_le_sub_left (score_classes_le_payload_classes support payload scoring) _

/-- When an equal-scored pair straddles a valid cutoff, the lowest
selected score and highest excluded score coincide. -/
theorem equal_pair_forces_cutoff_tie {I : Type*} (support : Finset I) (score : I → ℝ)
    (winner rival lowest highest : I)
    (selected : winner ∈ support) (excluded : rival ∉ support)
    (low_selected : lowest ∈ support) (high_excluded : highest ∉ support)
    (valid_top : ∀ i ∈ support, ∀ j ∉ support, score j ≤ score i)
    (low : ∀ i ∈ support, score lowest ≤ score i)
    (high : ∀ j ∉ support, score j ≤ score highest)
    (equal_pair : score winner = score rival) :
    score lowest = score highest := by
  apply le_antisymm
  · calc
      score lowest ≤ score winner := low winner selected
      _ = score rival := equal_pair
      _ ≤ score highest := high rival excluded
  · exact valid_top lowest low_selected highest high_excluded

end KAM.SelectedCloneCeiling

#print axioms KAM.SelectedCloneCeiling.score_classes_le_payload_classes
#print axioms KAM.SelectedCloneCeiling.clone_redundancy_le_score_redundancy
#print axioms KAM.SelectedCloneCeiling.equal_pair_forces_cutoff_tie

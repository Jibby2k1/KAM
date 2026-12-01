import Mathlib.Data.Finset.Card
import Mathlib.Data.List.Sort

/-!
A strict cutoff determines the selected IDs uniquely. If the selected
scores also decrease strictly, their output order is unique. A selector
can therefore use an independent fast path on rows with a strict boundary
and strict selected scores, and delegate other rows to the reference.
-/
namespace KAM.StrictTopKCertificate

variable {I S : Type*} [DecidableEq I] [LinearOrder S]

/-- The same size and strict selected-versus-excluded score separation
force two selections to agree as sets. -/
theorem separated_selection_unique (score : I → S) (left right : Finset I)
    (size : left.card = right.card)
    (leftCut : ∀ i ∈ left, ∀ j ∉ left, score j < score i)
    (rightCut : ∀ i ∈ right, ∀ j ∉ right, score j < score i) : left = right := by
  apply Finset.eq_of_subset_of_card_le _ size.ge
  intro i hi
  by_contra hnot
  have noSubset : ¬ right ⊆ left := by
    intro inclusion
    have equal := Finset.eq_of_subset_of_card_le inclusion size.le
    exact hnot (equal ▸ hi)
  obtain ⟨j, hj, hjNot⟩ := Finset.not_subset.mp noSubset
  exact lt_asymm (leftCut i hi j hjNot) (rightCut j hj i hnot)

/-- When both selectors expose strictly decreasing scores, a certified
strict cutoff determines the exact ordered selection. -/
theorem separated_strict_ranking_unique (score : I → S) (left right : List I)
    (size : left.length = right.length)
    (leftSorted : left.Sorted fun i j => score j < score i)
    (rightSorted : right.Sorted fun i j => score j < score i)
    (leftCut : ∀ i ∈ left, ∀ j ∉ left, score j < score i)
    (rightCut : ∀ i ∈ right, ∀ j ∉ right, score j < score i) : left = right := by
  letI : IsIrrefl I (fun i j => score j < score i) := ⟨fun i => lt_irrefl (score i)⟩
  letI : IsAntisymm I (fun i j => score j < score i) :=
    ⟨fun _ _ h₁ h₂ => (lt_asymm h₁ h₂).elim⟩
  have same : left.toFinset = right.toFinset := by
    apply separated_selection_unique score
    · rw [List.toFinset_card_of_nodup leftSorted.nodup,
          List.toFinset_card_of_nodup rightSorted.nodup, size]
    · simpa only [List.mem_toFinset] using leftCut
    · simpa only [List.mem_toFinset] using rightCut
  apply leftSorted.eq_of_mem_iff rightSorted
  intro i
  simpa only [List.mem_toFinset] using (show i ∈ left.toFinset ↔ i ∈ right.toFinset by rw [same])

end KAM.StrictTopKCertificate

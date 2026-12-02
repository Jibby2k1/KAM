import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Max
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

namespace KAM.TopKExceptionGeometry

open Finset

variable {α β : Type*} [DecidableEq α] [LinearOrder β]

def above (inventory : Finset α) (key : α → β) (item : α) : Finset α :=
  inventory.filter (fun other => key item < key other)

noncomputable def outrankingBackground (inventory gold : Finset α) (key : α → β) :
    Finset α := by
  classical
  exact (inventory \ gold).filter (fun other => ∃ item ∈ gold, key item < key other)

def complete (inventory gold : Finset α) (key : α → β) (size : ℕ) : Prop :=
  ∀ item ∈ gold, (above inventory key item).card < size

omit [DecidableEq α] in
theorem exists_weakest (gold : Finset α) (key : α → β) (nonempty : gold.Nonempty) :
    ∃ weakest ∈ gold, ∀ item ∈ gold, key weakest ≤ key item := by
  classical
  have imageNonempty : (gold.image key).Nonempty := nonempty.image key
  have present := (gold.image key).min'_mem imageNonempty
  obtain ⟨weakest, member, hkey⟩ := Finset.mem_image.mp present
  refine ⟨weakest, member, fun item itemMember => ?_⟩
  rw [hkey]
  exact (gold.image key).min'_le _ (Finset.mem_image.mpr ⟨item, itemMember, rfl⟩)

theorem above_weakest_sdiff (inventory gold : Finset α) (key : α → β) (weakest : α)
    (member : weakest ∈ gold) (least : ∀ item ∈ gold, key weakest ≤ key item) :
    above inventory key weakest \ gold = outrankingBackground inventory gold key := by
  classical
  ext other
  simp only [above, outrankingBackground, mem_sdiff, mem_filter]
  constructor
  · rintro ⟨⟨present, earlier⟩, outside⟩
    exact ⟨⟨present, outside⟩, weakest, member, earlier⟩
  · rintro ⟨⟨present, outside⟩, item, itemMember, earlier⟩
    exact ⟨⟨present, lt_of_le_of_lt (least item itemMember) earlier⟩, outside⟩

theorem above_weakest_inter (inventory gold : Finset α) (key : α → β) (weakest : α)
    (subset : gold ⊆ inventory) (least : ∀ item ∈ gold, key weakest ≤ key item)
    (unique : Function.Injective key) :
    above inventory key weakest ∩ gold = gold.erase weakest := by
  ext other
  simp only [above, mem_inter, mem_filter, mem_erase]
  constructor
  · rintro ⟨⟨_, earlier⟩, member⟩
    exact ⟨fun h => (ne_of_lt earlier) (congrArg key h.symm), member⟩
  · rintro ⟨distinct, member⟩
    refine ⟨⟨subset member, ?_⟩, member⟩
    exact lt_of_le_of_ne (least other member) (fun h => distinct (unique h.symm))

theorem weakest_rank (inventory gold : Finset α) (key : α → β) (weakest : α)
    (subset : gold ⊆ inventory) (member : weakest ∈ gold)
    (least : ∀ item ∈ gold, key weakest ≤ key item) (unique : Function.Injective key) :
    (above inventory key weakest).card + 1 =
      gold.card + (outrankingBackground inventory gold key).card := by
  have parts := Finset.card_sdiff_add_card_inter (above inventory key weakest) gold
  rw [above_weakest_sdiff inventory gold key weakest member least,
    above_weakest_inter inventory gold key weakest subset least unique] at parts
  have removed := Finset.card_erase_add_one member
  omega

theorem complete_iff_exception_count (inventory gold : Finset α) (key : α → β) (size : ℕ)
    (subset : gold ⊆ inventory) (nonempty : gold.Nonempty) (unique : Function.Injective key) :
    complete inventory gold key size ↔
      gold.card + (outrankingBackground inventory gold key).card ≤ size := by
  obtain ⟨weakest, member, least⟩ := exists_weakest gold key nonempty
  have rank := weakest_rank inventory gold key weakest subset member least unique
  constructor
  · intro covers
    have h := covers weakest member
    omega
  · intro reaches item itemMember
    have narrower : above inventory key item ⊆ above inventory key weakest := by
      intro other appears
      obtain ⟨present, earlier⟩ := Finset.mem_filter.mp appears
      exact Finset.mem_filter.mpr ⟨present, lt_of_le_of_lt (least item itemMember) earlier⟩
    have atMost := Finset.card_le_card narrower
    omega

theorem complete_iff_exception_witness (inventory gold : Finset α) (key : α → β) (size : ℕ)
    (subset : gold ⊆ inventory) (nonempty : gold.Nonempty) (unique : Function.Injective key) :
    complete inventory gold key size ↔
      ∃ except : Finset α, except ⊆ inventory \ gold ∧ gold.card + except.card ≤ size ∧
        ∀ item ∈ gold, ∀ other ∈ inventory \ gold, other ∉ except → key other < key item := by
  classical
  rw [complete_iff_exception_count inventory gold key size subset nonempty unique]
  constructor
  · intro count
    refine ⟨outrankingBackground inventory gold key, filter_subset _ _, count, ?_⟩
    intro item itemMember other otherMember outside
    apply lt_of_le_of_ne
    · apply le_of_not_gt
      intro aheadOfItem
      exact outside (Finset.mem_filter.mpr ⟨otherMember, item, itemMember, aheadOfItem⟩)
    · intro h
      have equal := unique h
      exact (Finset.mem_sdiff.mp otherMember).2 (equal ▸ itemMember)
  · rintro ⟨except, _, capacity, holds⟩
    have mustExcept : outrankingBackground inventory gold key ⊆ except := by
      intro other earlier
      obtain ⟨otherMember, item, itemMember, isAhead⟩ := Finset.mem_filter.mp earlier
      by_contra outside
      exact (lt_asymm isAhead) (holds item itemMember other otherMember outside)
    exact le_trans (Nat.add_le_add_left (Finset.card_le_card mustExcept) _) capacity

theorem lattice_ordinal_comparison (left right leftOrdinal rightOrdinal radius : ℝ)
    (step : 0 < radius) (perturbLower : -radius < rightOrdinal - leftOrdinal)
    (perturbUpper : rightOrdinal - leftOrdinal < radius)
    (gap : left = right ∨ left + radius ≤ right ∨ right + radius ≤ left) :
    left + leftOrdinal < right + rightOrdinal ↔
      left < right ∨ left = right ∧ leftOrdinal < rightOrdinal := by
  rcases gap with h | h | h
  · subst right
    simp
  · have unequal : left < right := by linarith
    have combined : left + leftOrdinal < right + rightOrdinal := by linarith
    simp [unequal, combined]
  · have unequal : right < left := by linarith
    have combined : right + rightOrdinal < left + leftOrdinal := by linarith
    simp [not_lt_of_gt unequal, not_lt_of_gt combined, ne_of_gt unequal]

end KAM.TopKExceptionGeometry

import Mathlib.Data.Finset.Card
import Mathlib.Data.Fintype.BigOperators

import Mathlib.Data.Fintype.Pi

/-!
### Finite state for independently addressable revisions

A catalog snapshot is a function from addresses to observable field
values. The same stored state supplies every address query. Two snapshots
that differ at any queried address cannot both be recovered from one
state. These claims concern a fixed decoder and count distinguishable
stored states, including any retained side information visible to it.
-/
namespace KAM.RevisionStateCapacity

variable {Address Value State : Type*}

noncomputable def correctSnapshots (panel : Finset (Address → Value))
    (write : (Address → Value) → State) (read : State → Address → Value) :
    Finset (Address → Value) := by
  classical
  exact panel.filter fun snapshot => read (write snapshot) = snapshot

/-- Distinct snapshots in the subset with every address correct require
exclusively assigned states. The panel may contain correlated snapshots. -/
theorem exact_snapshots_le_states [Fintype State]
    (panel : Finset (Address → Value)) (write : (Address → Value) → State)
    (read : State → Address → Value) :
    (correctSnapshots panel write read).card ≤ Fintype.card State := by
  classical
  let good := correctSnapshots panel write read
  have allExact : ∀ snapshot ∈ good, read (write snapshot) = snapshot := by
    intro snapshot hs
    exact (Finset.mem_filter.mp hs).2
  have distinct : Set.InjOn write (↑good : Set (Address → Value)) := by
    intro left hl right hr same
    have hleft := allExact left hl
    have hright := allExact right hr
    calc
      left = read (write left) := hleft.symm
      _ = read (write right) := congrArg read same
      _ = right := hright
  calc
    good.card = (good.image write).card := (Finset.card_image_of_injOn distinct).symm
    _ ≤ Fintype.card State := Finset.card_le_univ _

/-- A decoder exact at every address on the full product of possible
assignments requires at least `values ^ addresses` distinct stored states. -/
theorem exact_independent_assignments_require_product_state
    [Fintype Address] [DecidableEq Address] [Fintype Value] [Fintype State]
    (write : (Address → Value) → State) (read : State → Address → Value)
    (exact : ∀ snapshot address, read (write snapshot) address = snapshot address) :
    Fintype.card Value ^ Fintype.card Address ≤ Fintype.card State := by
  classical
  have all : correctSnapshots Finset.univ write read = Finset.univ := by
    ext snapshot
    have recovered : read (write snapshot) = snapshot := funext (exact snapshot)
    simp [correctSnapshots, recovered]
  have bound := exact_snapshots_le_states Finset.univ write read
  rw [all, Finset.card_univ, Fintype.card_fun] at bound
  exact bound

/-- Exact recovery of all binary revision masks therefore needs at least
one bit per independently revised address. -/
theorem binary_revision_masks_require_pow_two_states
    [Fintype Address] [DecidableEq Address] [Fintype State]
    (write : (Address → Bool) → State) (read : State → Address → Bool)
    (exact : ∀ snapshot address, read (write snapshot) address = snapshot address) :
    2 ^ Fintype.card Address ≤ Fintype.card State := by
  simpa using exact_independent_assignments_require_product_state write read exact

end KAM.RevisionStateCapacity

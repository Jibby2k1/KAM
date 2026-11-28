import Mathlib.Data.Finset.Card
import Mathlib.Data.Fintype.Card

namespace KAM.RoutingDepth

def observe {Address : Type*} (mask : Finset Address) (memory : Address → Address) :
    {i // i ∈ mask} → Address := fun i => memory i

def followTwo {Address : Type*} (memory : Address → Address) (start : Address) : Address :=
  let next := memory start
  memory next

theorem fixed_observation_congr {Address : Type*}
    (mask : Finset Address) (left right : Address → Address)
    (agree : ∀ i ∈ mask, left i = right i) : observe mask left = observe mask right := by
  funext i
  exact agree i i.property

/-- Every fixed mask with an unseen reachable address has a two-hop counterexample. -/
theorem unseen_second_hop_obstructs_fixed_read {Address : Type*} [DecidableEq Address]
    (mask : Finset Address) (start next : Address) (visible : start ∈ mask) (hidden : next ∉ mask)
    (read : ({i // i ∈ mask} → Address) → Address) :
    ¬ ∀ memory : Address → Address, read (observe mask memory) = followTwo memory start := by
  intro solve
  have distinct : start ≠ next := fun eq => hidden (eq ▸ visible)
  let a : Address → Address := fun _ => next
  let b : Address → Address := fun x => if x = next then start else next
  have same : observe mask a = observe mask b := by
    apply fixed_observation_congr
    intro i hi
    have different : i ≠ next := fun h => hidden (h ▸ hi)
    simp [a, b, different]
  have left : followTwo a start = next := rfl
  have right : followTwo b start = start := by simp [followTwo, b, distinct]
  have conflict : next = start := by
    calc
      next = read (observe mask a) := left.symm.trans (solve a).symm
      _ = read (observe mask b) := congrArg read same
      _ = start := (solve b).trans right
  exact distinct conflict.symm

/-- A fixed partial read cannot recover every two-hop payload in an address-only model. -/
theorem fixed_partial_read_not_universal {Address : Type*} [DecidableEq Address] [Fintype Address]
    (mask : Finset Address) (start : Address) (visible : start ∈ mask)
    (budget : mask.card < Fintype.card Address)
    (read : ({i // i ∈ mask} → Address) → Address) :
    ¬ ∀ memory : Address → Address, read (observe mask memory) = followTwo memory start := by
  have h : mask.card < (Finset.univ : Finset Address).card := by simpa using budget
  obtain ⟨next, _, hidden⟩ := Finset.exists_mem_notMem_of_card_lt_card h
  exact unseen_second_hop_obstructs_fixed_read mask start next visible hidden read

end KAM.RoutingDepth

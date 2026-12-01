import Mathlib.Data.Nat.Basic
import Mathlib.Data.Option.Basic

/-!
A typed identity check rejects never-observed keys. In an append-only
state, matching a key does not determine which write is current.
-/

namespace KAM.RevisionExactGuard

variable {Slot Key Value : Type*}

def verifyIdentity [DecidableEq Key] (keys : Slot → Key) (payload : Slot → Option Value)
    (query : Key) (selected : Slot) : Option Value :=
  if keys selected = query then payload selected else none

theorem never_observed_query_rejects_every_proposal [DecidableEq Key]
    (keys : Slot → Key) (payload : Slot → Option Value) (query : Key)
    (absent : ∀ slot, keys slot ≠ query) (selected : Slot) :
    verifyIdentity keys payload query selected = none := by
  simp [verifyIdentity, absent selected]

theorem returned_value_has_matching_key [DecidableEq Key]
    (keys : Slot → Key) (payload : Slot → Option Value) (query : Key) (selected : Slot)
    (value : Value) (returned : verifyIdentity keys payload query selected = some value) :
    keys selected = query ∧ payload selected = some value := by
  by_cases matched : keys selected = query
  · exact ⟨matched, by simpa [verifyIdentity, matched] using returned⟩
  · simp [verifyIdentity, matched] at returned

def isLatest (keys : Slot → Key) (age : Slot → Nat) (query : Key) (selected : Slot) : Prop :=
  keys selected = query ∧ ∀ other, keys other = query → age other ≤ age selected

theorem latest_matching_slot_is_unique (keys : Slot → Key) (age : Slot → Nat) (query : Key)
    (ordered : Function.Injective age) (a b : Slot)
    (ha : isLatest keys age query a) (hb : isLatest keys age query b) :
    a = b := ordered (Nat.le_antisymm (hb.2 a ha.1) (ha.2 b hb.1))

theorem verified_latest_slot_has_reference_answer [DecidableEq Key]
    (keys : Slot → Key) (payload : Slot → Option Value) (age : Slot → Nat) (query : Key)
    (ordered : Function.Injective age) (selected reference : Slot)
    (hs : isLatest keys age query selected) (hr : isLatest keys age query reference) :
    verifyIdentity keys payload query selected = payload reference := by
  have same := latest_matching_slot_is_unique keys age query ordered selected reference hs hr
  subst reference
  simp [verifyIdentity, hs.1]

theorem identity_only_can_return_payload_before_tombstone [DecidableEq Key]
    (query : Key) (olderValue : Value) :
    let keys : Bool → Key := fun _ => query
    let payload : Bool → Option Value := fun recent => if recent then none else some olderValue
    let age : Bool → Nat := fun recent => if recent then 1 else 0
    verifyIdentity keys payload query false = some olderValue ∧
      isLatest keys age query true ∧ verifyIdentity keys payload query true = none := by
  dsimp
  refine ⟨by simp [verifyIdentity], ⟨rfl, ?_⟩, by simp [verifyIdentity]⟩
  intro other _
  cases other <;> decide

end KAM.RevisionExactGuard

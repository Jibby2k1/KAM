import Mathlib.Data.List.TakeDrop
import Mathlib.Data.List.Basic

/-!
A smaller initial portion of a serialized key can be used to find candidate
byte offsets. Checking row alignment and the full key on those offsets
preserves the first matching row, even when offset candidates are spurious.
-/

namespace KAM.BoundedLookupPrefilter

variable {Byte : Type*} [DecidableEq Byte]

def fullMatch (storage key : List Byte) (stride offset : Nat) : Bool :=
  decide (offset % stride = 0 ∧ (storage.drop offset).take key.length = key)

def filteredMatch (storage key : List Byte) (prefixWidth stride offset : Nat) : Bool :=
  decide ((storage.drop offset).take prefixWidth = key.take prefixWidth) &&
    fullMatch storage key stride offset

omit [DecidableEq Byte] in
theorem complete_match_contains_prefix (key payload : List Byte) (prefixWidth : Nat)
    (bounded : prefixWidth ≤ key.length) (hfull : payload.take key.length = key) :
    payload.take prefixWidth = key.take prefixWidth := by
  have same := congrArg (List.take prefixWidth) hfull
  simpa [List.take_take, Nat.min_eq_left bounded] using same

theorem prefilter_predicates_equal (storage key : List Byte) (prefixWidth stride : Nat)
    (bounded : prefixWidth ≤ key.length) :
    filteredMatch storage key prefixWidth stride = fullMatch storage key stride := by
  funext offset
  by_cases chosen : offset % stride = 0 ∧ (storage.drop offset).take key.length = key
  · have same := complete_match_contains_prefix key (storage.drop offset) prefixWidth bounded chosen.2
    simp [filteredMatch, fullMatch, chosen, same]
  · simp [filteredMatch, fullMatch, chosen]

theorem first_aligned_match_unchanged (storage key : List Byte) (offsets : List Nat) (prefixWidth stride : Nat)
    (bounded : prefixWidth ≤ key.length) :
    offsets.find? (filteredMatch storage key prefixWidth stride) =
      offsets.find? (fullMatch storage key stride) := by
  rw [prefilter_predicates_equal storage key prefixWidth stride bounded]

end KAM.BoundedLookupPrefilter

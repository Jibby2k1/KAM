import Mathlib.Data.List.Basic

/-!
### Token-permutation fixtures for position-diverse training

The four lists are the unchanged query prefix, earlier evidence, crossed
background and unchanged endpoint suffix. Tokenizer boundaries are premises of
the list model. The experiment checks those boundaries before relocation.
-/

namespace KAM.TokenRelocation

def original {T : Type*} (query payload crossed suffix : List T) : List T :=
  query ++ ((payload ++ crossed) ++ suffix)

def relocate {T : Type*} (query payload crossed suffix : List T) : List T :=
  query ++ ((crossed ++ payload) ++ suffix)

theorem relocation_perm {T : Type*} (query payload crossed suffix : List T) :
    (original query payload crossed suffix).Perm (relocate query payload crossed suffix) := by
  exact List.Perm.append_left query (List.Perm.append_right suffix List.perm_append_comm)

theorem relocation_preserves_length {T : Type*} (query payload crossed suffix : List T) :
    (relocate query payload crossed suffix).length = (original query payload crossed suffix).length := by
  exact (relocation_perm query payload crossed suffix).length_eq.symm

theorem relocation_preserves_query {T : Type*} (query payload crossed suffix : List T) :
    (relocate query payload crossed suffix).take query.length = query := by
  exact List.take_left

theorem relocation_preserves_suffix {T : Type*} (query payload crossed suffix : List T) :
    (relocate query payload crossed suffix).drop (query.length + crossed.length + payload.length) = suffix := by
  simpa only [List.length_append, relocate, List.append_assoc, Nat.add_assoc] using
    (List.drop_left (l₁ := (query ++ crossed) ++ payload) (l₂ := suffix))

theorem relocation_places_payload {T : Type*} (query payload crossed suffix : List T) :
    ((relocate query payload crossed suffix).drop (query.length + crossed.length)).take payload.length = payload := by
  have split : relocate query payload crossed suffix = (query ++ crossed) ++ (payload ++ suffix) := by
    simp only [relocate, List.append_assoc]
  rw [split, ← List.length_append, List.drop_left, List.take_left]

end KAM.TokenRelocation

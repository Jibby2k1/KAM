import Mathlib.Data.List.Basic

/-!
### Exact archive answers under several permitted interpretations

The list represents all permitted fully specified query tuples. A tuple lookup
has already applied the typed address and both visibility clocks. Agreement
is on an exact edition, so equality of numeric payloads alone is insufficient.
-/

namespace KAM.ArchiveInterpretations

variable {Choice Edition : Type*} [DecidableEq Edition]

def answer (lookup : Choice → Option Edition) : List Choice → Option Edition
  | [] => none
  | first :: rest =>
    match lookup first with
    | none => none
    | some edition =>
      if rest.all (fun choice => decide (lookup choice = some edition))
      then some edition else none

theorem answer_iff (lookup : Choice → Option Edition) (choices : List Choice) (edition : Edition) :
    answer lookup choices = some edition ↔
      choices ≠ [] ∧ ∀ choice ∈ choices, lookup choice = some edition := by
  cases choices with
  | nil => simp [answer]
  | cons first rest =>
    cases h : lookup first with
    | none => simp [answer, h]
    | some value =>
      by_cases agree : ∀ choice ∈ rest, lookup choice = some value
      · have flag : rest.all (fun choice => decide (lookup choice = some value)) = true := by
          simpa [List.all_eq_true] using agree
        simp only [answer, h, flag, if_true, Option.some.injEq]
        constructor
        · intro eq
          subst edition
          refine ⟨by simp, ?_⟩
          intro choice member
          rcases List.mem_cons.mp member with eq | tail
          · exact eq ▸ h
          · exact agree choice tail
        · intro hall
          exact Option.some.inj (h.symm.trans (hall.2 first List.mem_cons_self))
      · have flag : rest.all (fun choice => decide (lookup choice = some value)) = false := by
          cases a : rest.all (fun choice => decide (lookup choice = some value)) with
          | false => rfl
          | true =>
            exact False.elim (agree (by simpa [List.all_eq_true] using a))
        constructor
        · simp [answer, h, flag]
        · intro hall
          exfalso
          have eq : value = edition := Option.some.inj (h.symm.trans (hall.2 first List.mem_cons_self))
          exact agree (fun choice tail => eq ▸ hall.2 choice (List.mem_cons_of_mem first tail))

theorem missing_view_abstains (lookup : Choice → Option Edition) (choices : List Choice)
    (choice : Choice) (member : choice ∈ choices) (missing : lookup choice = none) :
    answer lookup choices = none := by
  cases h : answer lookup choices with
  | none => rfl
  | some edition =>
    have certified := ((answer_iff lookup choices edition).mp h).2 choice member
    rw [missing] at certified
    contradiction

theorem disagreement_abstains (lookup : Choice → Option Edition) (choices : List Choice)
    (left right : Choice) (hl : left ∈ choices) (hr : right ∈ choices)
    (different : lookup left ≠ lookup right) : answer lookup choices = none := by
  cases h : answer lookup choices with
  | none => rfl
  | some edition =>
    have each := ((answer_iff lookup choices edition).mp h).2
    exact False.elim (different ((each left hl).trans (each right hr).symm))

theorem supported_clarification_preserves (lookup : Choice → Option Edition)
    (broad narrow : List Choice) (subset : ∀ choice ∈ narrow, choice ∈ broad) (nonempty : narrow ≠ [])
    (edition : Edition) (accepted : answer lookup broad = some edition) :
    answer lookup narrow = some edition := by
  have each := ((answer_iff lookup broad edition).mp accepted).2
  exact (answer_iff lookup narrow edition).mpr ⟨nonempty, fun choice member => each choice (subset choice member)⟩

theorem equivalent_choice_sets_preserve (lookup : Choice → Option Edition)
    (left right : List Choice) (same : ∀ choice, choice ∈ left ↔ choice ∈ right) :
    answer lookup left = answer lookup right := by
  have transfer : ∀ a b : List Choice, (∀ choice, choice ∈ a ↔ choice ∈ b) →
      ∀ edition, answer lookup a = some edition → answer lookup b = some edition := by
    intro a b same' edition accepted
    have nonempty : b ≠ [] := by
      intro eq
      subst b
      cases a with
      | nil => simp [answer] at accepted
      | cons c cs => simpa using (same' c).mp List.mem_cons_self
    exact supported_clarification_preserves lookup a b (fun c member => (same' c).mpr member)
      nonempty edition accepted
  cases a : answer lookup left with
  | some edition => exact (transfer left right same edition a).symm
  | none =>
    cases b : answer lookup right with
    | none => rfl
    | some edition =>
      have impossible := transfer right left (fun c => (same c).symm) edition b
      rw [a] at impossible
      contradiction

end KAM.ArchiveInterpretations

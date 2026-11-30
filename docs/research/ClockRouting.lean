import Mathlib.Data.Option.Basic

/-!
A request may specify a single clock or leave either clock plausible.
An executor for a known clock has already filtered the exact address and
the eligible archive. Agreement permits an answer under an ambiguous
request. A clock with no eligible result also cannot certify an edition.
-/

namespace KAM.ClockRouting

inductive Clock where
  | source
  | publication
  deriving DecidableEq

inductive Query where
  | specified (clock : Clock)
  | ambiguous

variable {Edition : Type*} [DecidableEq Edition]

def permits : Query → Clock → Prop
  | .specified clock, other => other = clock
  | .ambiguous, _ => True

def answer (lookup : Clock → Option Edition) : Query → Option Edition
  | .specified clock => lookup clock
  | .ambiguous =>
    if lookup .source = lookup .publication then lookup .source else none

theorem specified_answer (lookup : Clock → Option Edition) (clock : Clock) :
    answer lookup (.specified clock) = lookup clock := rfl

/-- The executor returns an edition exactly when every permitted clock certifies it. -/
theorem answer_iff_every_permitted (lookup : Clock → Option Edition) (query : Query)
    (edition : Edition) :
    answer lookup query = some edition ↔
      ∀ clock, permits query clock → lookup clock = some edition := by
  cases query with
  | specified clock =>
    constructor
    · intro h other allowed
      have equality : other = clock := allowed
      simpa [answer, equality] using h
    · intro h
      exact h clock rfl
  | ambiguous =>
    constructor
    · intro h clock _
      by_cases agree : lookup .source = lookup .publication
      · have source : lookup .source = some edition := by simpa [answer, agree] using h
        cases clock with
        | source => exact source
        | publication => exact agree.symm.trans source
      · simp [answer, agree] at h
    · intro h
      have source : lookup .source = some edition := h .source trivial
      have published : lookup .publication = some edition := h .publication trivial
      simp [answer, source, published]

/-- Disagreement forces an abstention even when both clock lookups return an edition. -/
theorem ambiguous_disagreement (lookup : Clock → Option Edition)
    (h : lookup .source ≠ lookup .publication) :
    answer lookup .ambiguous = none := by simp [answer, h]

/-- Each return under ambiguity survives a clarification that selects either clock. -/
theorem clarification_preserves_answer (lookup : Clock → Option Edition)
    (edition : Edition) (clock : Clock)
    (h : answer lookup .ambiguous = some edition) :
    answer lookup (.specified clock) = some edition :=
  (answer_iff_every_permitted lookup .ambiguous edition).mp h clock trivial

/-- Abstaining means no edition satisfies every permitted interpretation. -/
theorem abstention_iff_no_universal_edition (lookup : Clock → Option Edition) (query : Query) :
    answer lookup query = none ↔
      ¬ ∃ edition, ∀ clock, permits query clock → lookup clock = some edition := by
  constructor
  · intro empty ⟨edition, witness⟩
    have found := (answer_iff_every_permitted lookup query edition).mpr witness
    rw [empty] at found
    cases found
  · intro impossible
    cases h : answer lookup query with
    | none => rfl
    | some edition =>
      exact (impossible ⟨edition, (answer_iff_every_permitted lookup query edition).mp h⟩).elim

end KAM.ClockRouting

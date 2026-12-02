import Mathlib.Data.Real.Basic
import Mathlib.Tactic.FieldSimp

namespace KAM.FirstAttentionAliasRank

/- The position argument can include any unchanged absolute or rotary metadata. -/
def firstScore {P T Q K V : Type*} (q : P → T → Q) (k : P → T → K) (compare : Q → K → V)
    (context : P → T) (query source : P) : V :=
  compare (q query (context query)) (k source (context source))

theorem equal_query_key_rows_preserve_first_score {P T Q K V : Type*}
    {q : P → T → Q} {k : P → T → K} {compare : Q → K → V} {left right : P → T}
    {query source : P} (sameQuery : left query = right query) (sameKey : left source = right source) :
    firstScore q k compare left query source = firstScore q k compare right query source := by
  simp only [firstScore, sameQuery, sameKey]

theorem equal_candidate_rows_preserve_restricted_table {P T Q K V I : Type*}
    {q : P → T → Q} {k : P → T → K} {compare : Q → K → V} {left right : P → T}
    {query : P} (slots : I → P) (sameQuery : left query = right query)
    (sameCandidates : ∀ i, left (slots i) = right (slots i)) :
    (fun i => firstScore q k compare left query (slots i)) =
      fun i => firstScore q k compare right query (slots i) := by
  funext i
  exact equal_query_key_rows_preserve_first_score sameQuery (sameCandidates i)

theorem restricted_reader_cannot_satisfy_both {V I A : Type*}
    (choose : (I → V) → A) {left right : I → V} {first second : A}
    (same : left = right) (different : first ≠ second) :
    ¬ (choose left = first ∧ choose right = second) := by
  rintro ⟨one, two⟩
  exact different (one.symm.trans (same ▸ two))

theorem restricted_reader_two_view_count {V I A : Type*} [DecidableEq A]
    (choose : (I → V) → A) {left right : I → V} {first second : A}
    (same : left = right) (different : first ≠ second) :
    (if choose left = first then (1 : ℕ) else 0) +
      (if choose right = second then (1 : ℕ) else 0) ≤ 1 := by
  subst right
  by_cases one : choose left = first
  · simp [one, different]
  · by_cases two : choose left = second
    · simp [two, Ne.symm different]
    · simp [one, two]

theorem shared_denominator_cancels (left right total : ℝ) (rightKnown : right ≠ 0) (totalKnown : total ≠ 0) :
    (left / total) / (right / total) = left / right := by
  field_simp

theorem different_denominators_preserve_restricted_odds (left right totalA totalB : ℝ)
    (rightKnown : right ≠ 0) (a : totalA ≠ 0) (b : totalB ≠ 0) :
    (left / totalA) / (right / totalA) = (left / totalB) / (right / totalB) := by
  rw [shared_denominator_cancels left right totalA rightKnown a,
      shared_denominator_cancels left right totalB rightKnown b]

def typedMatch {A : Type*} [DecidableEq A] (query record : A) : ℕ :=
  if query = record then 1 else 0

theorem contextualized_unique_alias_ranks_first {A : Type*} [DecidableEq A]
    {query left right : A} (target : query = left) (different : left ≠ right) :
    typedMatch query right < typedMatch query left := by
  subst query
  simp [typedMatch, different]

end KAM.FirstAttentionAliasRank

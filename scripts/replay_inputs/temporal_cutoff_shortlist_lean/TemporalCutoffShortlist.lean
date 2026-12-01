import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Max
import Mathlib.Data.Finset.Union
import Mathlib.Data.Int.Order.Basic

/-! The minimum original-row shortlist preserving exact as-of support. -/

namespace KAM.TemporalCutoffShortlist

structure Query (Key : Type*) where
  key : Key
  cutoff : ℤ
  deriving DecidableEq

section

variable {Row Key : Type*} [DecidableEq Key]
variable (keyOf : Row → Key) (issued : Row → ℤ)

def visible (bank : Finset Row) (query : Query Key) : Finset Row :=
  bank.filter (fun row => keyOf row = query.key ∧ issued row ≤ query.cutoff)

theorem mem_visible {bank : Finset Row} {query : Query Key} {row : Row} :
    row ∈ visible keyOf issued bank query ↔
      row ∈ bank ∧ keyOf row = query.key ∧ issued row ≤ query.cutoff :=
  Finset.mem_filter

variable [LinearOrder Row]

def winner (bank : Finset Row) (query : Query Key) : Option Row :=
  if h : (visible keyOf issued bank query).Nonempty
  then some ((visible keyOf issued bank query).max' h)
  else none

theorem winner_eq_none_iff {bank : Finset Row} {query : Query Key} :
    winner keyOf issued bank query = none ↔
      ¬ (visible keyOf issued bank query).Nonempty := by
  unfold winner
  split <;> simp_all

theorem winner_eq_some_iff {bank : Finset Row} {query : Query Key} {row : Row} :
    winner keyOf issued bank query = some row ↔
      row ∈ visible keyOf issued bank query ∧
        ∀ other ∈ visible keyOf issued bank query, other ≤ row := by
  unfold winner
  split
  next h =>
    constructor
    · intro selected
      rw [← Option.some.inj selected]
      exact ⟨Finset.max'_mem _ _, fun other mem => Finset.le_max' _ other mem⟩
    · rintro ⟨mem, greatest⟩
      exact congrArg some (le_antisymm (Finset.max'_le _ _ _ greatest) (Finset.le_max' _ _ mem))
  next empty =>
    constructor
    · intro impossible
      cases impossible
    · rintro ⟨mem, _⟩
      exact False.elim (empty ⟨row, mem⟩)

/-- The fixed order may be implemented by lexicographic (issuer time, stable row ID). -/
theorem winner_lex_priority
    (tieId : Row → ℕ)
    (ordered : ∀ x y, x ≤ y ↔ issued x < issued y ∨
      (issued x = issued y ∧ tieId x ≤ tieId y))
    {bank : Finset Row} {query : Query Key} {row other : Row}
    (selected : winner keyOf issued bank query = some row)
    (alternative : other ∈ visible keyOf issued bank query) :
    issued other < issued row ∨ (issued other = issued row ∧ tieId other ≤ tieId row) :=
  (ordered other row).mp ((winner_eq_some_iff keyOf issued).mp selected |>.2 other alternative)

/-- With immutable query fields a subset cannot turn absence into support. -/
theorem absence_preserved {bank retained : Finset Row} {query : Query Key}
    (sub : retained ⊆ bank) (absent : winner keyOf issued bank query = none) :
    winner keyOf issued retained query = none := by
  apply (winner_eq_none_iff keyOf issued).2
  rintro ⟨row, mem⟩
  obtain ⟨kept, matched, past⟩ := (mem_visible keyOf issued).1 mem
  exact (winner_eq_none_iff keyOf issued).1 absent
    ⟨row, (mem_visible keyOf issued).2 ⟨sub kept, matched, past⟩⟩

/-- Restricting the bank and retaining the winner preserves that same exact row. -/
theorem winner_preserved_if_retained {bank retained : Finset Row}
    {query : Query Key} {row : Row}
    (sub : retained ⊆ bank) (selected : winner keyOf issued bank query = some row)
    (kept : row ∈ retained) : winner keyOf issued retained query = some row := by
  obtain ⟨mem, greatest⟩ := (winner_eq_some_iff keyOf issued).1 selected
  obtain ⟨_, matched, past⟩ := (mem_visible keyOf issued).1 mem
  apply (winner_eq_some_iff keyOf issued).2
  refine ⟨(mem_visible keyOf issued).2 ⟨kept, matched, past⟩, ?_⟩
  intro other possible
  obtain ⟨h₁, h₂, h₃⟩ := (mem_visible keyOf issued).1 possible
  exact greatest other ((mem_visible keyOf issued).2 ⟨sub h₁, h₂, h₃⟩)

/-- Union of all nonempty reference winners over the locked query set. -/
def required (bank : Finset Row) (queries : Finset (Query Key)) : Finset Row :=
  queries.biUnion fun query =>
    match winner keyOf issued bank query with
    | none => ∅
    | some row => {row}

theorem mem_required {bank : Finset Row} {queries : Finset (Query Key)} {row : Row} :
    row ∈ required keyOf issued bank queries ↔
      ∃ query ∈ queries, winner keyOf issued bank query = some row := by
  unfold required
  rw [Finset.mem_biUnion]
  apply exists_congr
  intro q
  apply and_congr_right'
  cases winner keyOf issued bank q <;> simp [eq_comm]

theorem required_subset_bank (bank : Finset Row) (queries : Finset (Query Key)) :
    required keyOf issued bank queries ⊆ bank := by
  intro row mem
  obtain ⟨q, _, selected⟩ := (mem_required keyOf issued).1 mem
  exact ((mem_visible keyOf issued).1 ((winner_eq_some_iff keyOf issued).1 selected).1).1

def preserves (bank retained : Finset Row) (queries : Finset (Query Key)) : Prop :=
  ∀ query ∈ queries, winner keyOf issued retained query = winner keyOf issued bank query

theorem preserves_iff_contains_required {bank retained : Finset Row}
    {queries : Finset (Query Key)} (sub : retained ⊆ bank) :
    preserves keyOf issued bank retained queries ↔ required keyOf issued bank queries ⊆ retained := by
  constructor
  · intro same row mem
    obtain ⟨query, queried, selected⟩ := (mem_required keyOf issued).1 mem
    rw [← same query queried] at selected
    exact ((mem_visible keyOf issued).1 ((winner_eq_some_iff keyOf issued).1 selected).1).1
  · intro keeps query queried
    cases selected : winner keyOf issued bank query with
    | none => exact absence_preserved keyOf issued sub selected
    | some row =>
      exact winner_preserved_if_retained keyOf issued sub selected
        (keeps ((mem_required keyOf issued).2 ⟨query, queried, selected⟩))

theorem required_preserves (bank : Finset Row) (queries : Finset (Query Key)) :
    preserves keyOf issued bank (required keyOf issued bank queries) queries :=
  (preserves_iff_contains_required keyOf issued (required_subset_bank keyOf issued bank queries)).2
    (fun _ mem => mem)

theorem required_is_unique_minimum {bank retained : Finset Row}
    {queries : Finset (Query Key)} (sub : retained ⊆ bank)
    (same : preserves keyOf issued bank retained queries) :
    (required keyOf issued bank queries).card ≤ retained.card ∧
      (retained.card = (required keyOf issued bank queries).card ↔
        retained = required keyOf issued bank queries) := by
  have contains := (preserves_iff_contains_required keyOf issued sub).1 same
  refine ⟨Finset.card_le_card contains, ?_⟩
  constructor
  · intro cards
    exact (Finset.eq_of_subset_of_card_le contains (Nat.le_of_eq cards)).symm
  · exact congrArg Finset.card

theorem budget_feasible_iff (bank : Finset Row) (queries : Finset (Query Key)) (k : ℕ) :
    (∃ retained, retained ⊆ bank ∧ preserves keyOf issued bank retained queries ∧ retained.card ≤ k)
      ↔ (required keyOf issued bank queries).card ≤ k := by
  constructor
  · rintro ⟨retained, sub, same, size⟩
    exact (required_is_unique_minimum keyOf issued sub same).1.trans size
  · intro size
    exact ⟨required keyOf issued bank queries, required_subset_bank keyOf issued bank queries,
      required_preserves keyOf issued bank queries, size⟩

end

end KAM.TemporalCutoffShortlist

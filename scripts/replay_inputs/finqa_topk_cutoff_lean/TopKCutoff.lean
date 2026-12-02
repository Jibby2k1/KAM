import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Max
import Mathlib.Data.Fintype.Card
import Lean.Elab.Tactic.Omega

namespace KAM.TopKCutoff

section Ordered

variable {I : Type*} [LinearOrder I]

/-- The order is the total order actually used by retrieval, including any stable tie key. -/
def ahead (pool : Finset I) (row : I) : Finset I := pool.filter (· < row)

/-- A row enters top k exactly when fewer than k pool rows precede it. -/
def topK (pool : Finset I) (k : ℕ) : Finset I := pool.filter fun row => (ahead pool row).card < k

/-- Relevant rows are removed before counting blockers ahead of a given row. -/
def nonrequiredAhead (pool support : Finset I) (row : I) : Finset I := ahead (pool \ support) row

theorem empty_support_always_complete (pool : Finset I) (k : ℕ) :
    ∅ ⊆ topK pool k :=
  Finset.empty_subset _

theorem ahead_card_monotone (pool : Finset I) {a b : I} (hab : a ≤ b) :
    (ahead pool a).card ≤ (ahead pool b).card := by
  apply Finset.card_le_card
  intro x hx
  rw [ahead, Finset.mem_filter] at hx ⊢
  exact ⟨hx.1, lt_of_lt_of_le hx.2 hab⟩

/-- Inclusive position of the worst required row splits into required rows and blockers. -/
theorem worst_position_exact (pool support : Finset I) (hsub : support ⊆ pool)
    (hne : support.Nonempty) :
    (ahead pool (support.max' hne)).card + 1 =
      (nonrequiredAhead pool support (support.max' hne)).card + support.card := by
  let w := support.max' hne
  have hw : w ∈ support := support.max'_mem hne
  have hprefix : support ⊆ insert w (ahead pool w) := by
    intro i hi
    have hiw : i ≤ w := support.le_max' i hi
    rw [Finset.mem_insert]
    exact (lt_or_eq_of_le hiw).elim
      (fun h => Or.inr (Finset.mem_filter.mpr ⟨hsub hi, h⟩)) Or.inl
  have hdiff : insert w (ahead pool w) \ support = nonrequiredAhead pool support w := by
    ext i
    simp only [nonrequiredAhead, ahead, Finset.mem_insert, Finset.mem_filter, Finset.mem_sdiff]
    constructor
    · rintro ⟨heq | ⟨hp, hiw⟩, hn⟩
      · exact (hn (heq.symm ▸ hw)).elim
      · exact ⟨⟨hp, hn⟩, hiw⟩
    · rintro ⟨⟨hp, hn⟩, hiw⟩
      exact ⟨Or.inr ⟨hp, hiw⟩, hn⟩
  have hw_not : w ∉ ahead pool w := fun h => (lt_irrefl w) (Finset.mem_filter.mp h).2
  have hcard := Finset.card_sdiff_add_card_eq_card hprefix
  rw [hdiff, Finset.card_insert_of_notMem hw_not] at hcard
  exact hcard.symm

/-- Every support fits iff the worst one fits, under the same stable total order. -/
theorem complete_iff_worst_rank (pool support : Finset I) (k : ℕ)
    (hsub : support ⊆ pool) (hne : support.Nonempty) :
    support ⊆ topK pool k ↔ (ahead pool (support.max' hne)).card < k := by
  constructor
  · intro h
    exact (Finset.mem_filter.mp (h (support.max'_mem hne))).2
  · intro hrank i hi
    exact Finset.mem_filter.mpr ⟨hsub hi,
      lt_of_le_of_lt (ahead_card_monotone pool (support.le_max' i hi)) hrank⟩

/-- Exact top-k criterion, including the support budget needed before Nat subtraction. -/
theorem complete_iff_budget_and_blockers (pool support : Finset I) (k : ℕ)
    (hsub : support ⊆ pool) (hne : support.Nonempty) :
    support ⊆ topK pool k ↔
      support.card ≤ k ∧ (nonrequiredAhead pool support (support.max' hne)).card ≤ k - support.card := by
  rw [complete_iff_worst_rank pool support k hsub hne]
  have hsplit := worst_position_exact pool support hsub hne
  omega

theorem complete_iff_blockers_within_budget (pool support : Finset I) (k : ℕ)
    (hsub : support ⊆ pool) (hne : support.Nonempty) (hfit : support.card ≤ k) :
    support ⊆ topK pool k ↔
      (nonrequiredAhead pool support (support.max' hne)).card ≤ k - support.card := by
  rw [complete_iff_budget_and_blockers pool support k hsub hne, and_iff_right hfit]

/-- Counts of competing rows split exactly into rival and other background. -/
theorem blocker_partition (pool support rival : Finset I) (row : I) :
    ((nonrequiredAhead pool support row).filter (· ∈ rival)).card +
      ((nonrequiredAhead pool support row).filter (· ∉ rival)).card =
        (nonrequiredAhead pool support row).card :=
  Finset.filter_card_add_filter_neg_card_eq_card (fun x => x ∈ rival)

/-- Original failure is exactly the combined role counts exceeding feasible slack. -/
theorem original_failure_iff_role_sum (pool support rival : Finset I) (k : ℕ)
    (hsub : support ⊆ pool) (hne : support.Nonempty) (hfit : support.card ≤ k) :
    ¬support ⊆ topK pool k ↔ k - support.card <
      ((nonrequiredAhead pool support (support.max' hne)).filter (· ∈ rival)).card +
      ((nonrequiredAhead pool support (support.max' hne)).filter (· ∉ rival)).card := by
  rw [complete_iff_blockers_within_budget pool support k hsub hne hfit, not_le, blocker_partition]

/-- Keep requested supports and the designated rival rows, in the original total order. -/
def onlyRivals (pool support rival : Finset I) : Finset I :=
  pool.filter fun row => row ∈ support ∨ row ∈ rival

/-- Remove designated rival rows except any that are requested supports. -/
def withoutRivals (pool support rival : Finset I) : Finset I :=
  pool.filter fun row => row ∈ support ∨ row ∉ rival

theorem only_rivals_blocker_set (pool support rival : Finset I) (row : I) :
    nonrequiredAhead (onlyRivals pool support rival) support row =
      (nonrequiredAhead pool support row).filter (· ∈ rival) := by
  ext x
  simp only [nonrequiredAhead, onlyRivals, ahead, Finset.mem_filter, Finset.mem_sdiff]
  constructor
  · rintro ⟨⟨⟨hp, hs | hr⟩, hn⟩, hl⟩
    · exact (hn hs).elim
    · exact ⟨⟨⟨hp, hn⟩, hl⟩, hr⟩
  · rintro ⟨⟨⟨hp, hn⟩, hl⟩, hr⟩
    exact ⟨⟨⟨hp, Or.inr hr⟩, hn⟩, hl⟩

theorem without_rivals_blocker_set (pool support rival : Finset I) (row : I) :
    nonrequiredAhead (withoutRivals pool support rival) support row =
      (nonrequiredAhead pool support row).filter (· ∉ rival) := by
  ext x
  simp only [nonrequiredAhead, withoutRivals, ahead, Finset.mem_filter, Finset.mem_sdiff]
  constructor
  · rintro ⟨⟨⟨hp, hs | hr⟩, hn⟩, hl⟩
    · exact (hn hs).elim
    · exact ⟨⟨⟨hp, hn⟩, hl⟩, hr⟩
  · rintro ⟨⟨⟨hp, hn⟩, hl⟩, hr⟩
    exact ⟨⟨⟨hp, Or.inr hr⟩, hn⟩, hl⟩

/-- A rival-only obstruction occurs iff rival competitors alone exceed the remaining slots. -/
theorem rivals_alone_fail_iff (pool support rival : Finset I) (k : ℕ)
    (hsub : support ⊆ pool) (hne : support.Nonempty) (hfit : support.card ≤ k) :
    ¬support ⊆ topK (onlyRivals pool support rival) k ↔
      k - support.card < ((nonrequiredAhead pool support (support.max' hne)).filter (· ∈ rival)).card := by
  have kept : support ⊆ onlyRivals pool support rival :=
    fun _ hs => Finset.mem_filter.mpr ⟨hsub hs, Or.inl hs⟩
  rw [complete_iff_blockers_within_budget _ _ _ kept hne hfit, only_rivals_blocker_set, not_le]

/-- A background-only obstruction occurs iff other competitors alone exceed the remaining slots. -/
theorem background_alone_fail_iff (pool support rival : Finset I) (k : ℕ)
    (hsub : support ⊆ pool) (hne : support.Nonempty) (hfit : support.card ≤ k) :
    ¬support ⊆ topK (withoutRivals pool support rival) k ↔
      k - support.card < ((nonrequiredAhead pool support (support.max' hne)).filter (· ∉ rival)).card := by
  have kept : support ⊆ withoutRivals pool support rival :=
    fun _ hs => Finset.mem_filter.mpr ⟨hsub hs, Or.inl hs⟩
  rw [complete_iff_blockers_within_budget _ _ _ kept hne hfit, without_rivals_blocker_set, not_le]

end Ordered

/-- Each observed failure lies in exactly the role pattern determined by two fixed counts. -/
theorem blocker_failure_cases (slack r b : ℕ) :
    slack < r + b ↔
      (slack < r ∧ b ≤ slack) ∨
      (r ≤ slack ∧ slack < b) ∨
      (slack < r ∧ slack < b) ∨
      (r ≤ slack ∧ b ≤ slack ∧ slack < r + b) := by
  omega

section TwinExample

/-- Earlier position means higher priority. Candidate ordinals stay shared across all runs. -/
def exampleTop (pos : Fin 6 → Fin 6) : Finset (Fin 6) :=
  Finset.univ.filter fun row =>
    ((Finset.univ : Finset (Fin 6)).filter fun other => pos other < pos row).card < 3

def oldA (i : Fin 6) : Fin 6 :=
  if i = 0 then 3 else if i = 1 then 4 else if i = 2 then 0 else
    if i = 3 then 1 else if i = 4 then 2 else 5
def oldB (i : Fin 6) : Fin 6 := if i = 0 then 4 else if i = 1 then 3 else oldA i
def newA (i : Fin 6) : Fin 6 := if i = 0 then 1 else if i = 1 then 0 else i
def newB (i : Fin 6) : Fin 6 := i

/-- All four rankings are injective, so the example needs no raw-score ties. -/
theorem example_rankings_injective :
    Function.Injective oldA ∧ Function.Injective oldB ∧
    Function.Injective newA ∧ Function.Injective newB := by
  decide

/-- On a single ordinary pool, support improves for both twins and strict reversal fails. -/
theorem example_complete_up_strict_down :
    0 ∉ exampleTop oldA ∧ 1 ∉ exampleTop oldB ∧
    oldA 0 < oldA 1 ∧ oldB 1 < oldB 0 ∧
    0 ∈ exampleTop newA ∧ 1 ∈ exampleTop newB ∧
    newA 1 < newA 0 ∧ newB 0 < newB 1 := by
  decide

end TwinExample
end KAM.TopKCutoff

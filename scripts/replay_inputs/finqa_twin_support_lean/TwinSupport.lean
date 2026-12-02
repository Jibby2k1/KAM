import Mathlib.Data.Finset.Card
import Mathlib.Data.Real.Basic
import Lean.Elab.Tactic.Omega
import Mathlib.Tactic.Push

namespace KAM.TwinSupport

variable {I : Type*} [DecidableEq I]

/-- All evidence unique to one twin ranks strictly above all evidence unique to the other. -/
def ExclusiveWin (score : I → ℝ) (A B : Finset I) : Prop :=
  ∀ a ∈ A \ B, ∀ b ∈ B \ A, score b < score a

/-- A common strict scorer cannot satisfy both twins when each has exclusive evidence. -/
theorem exclusive_twins_cannot_both_win
    (score : I → ℝ) (A B : Finset I)
    (fromA : (A \ B).Nonempty) (fromB : (B \ A).Nonempty) :
    ¬ (ExclusiveWin score A B ∧ ExclusiveWin score B A) := by
  rintro ⟨left, right⟩
  obtain ⟨a, ha⟩ := fromA
  obtain ⟨b, hb⟩ := fromB
  exact (lt_asymm (left a ha b hb)) (right b hb a ha)

/-- The strict criterion is vacuous simultaneously exactly when the supports are nested. -/
theorem shared_exclusive_win_iff_nested (A B : Finset I) :
    (∃ score : I → ℝ, ExclusiveWin score A B ∧ ExclusiveWin score B A) ↔ A ⊆ B ∨ B ⊆ A := by
  classical
  constructor
  · rintro ⟨score, left, right⟩
    by_contra! notNested
    have hx : (A \ B).Nonempty := Finset.sdiff_nonempty.mpr notNested.1
    have hy : (B \ A).Nonempty := Finset.sdiff_nonempty.mpr notNested.2
    exact exclusive_twins_cannot_both_win score A B hx hy ⟨left, right⟩
  · rintro (shared | shared)
    · refine ⟨fun _ => 0, ?_, ?_⟩
      · intro a ha _ _
        exact ((Finset.mem_sdiff.mp ha).2 (shared (Finset.mem_sdiff.mp ha).1)).elim
      · intro _ _ b hb
        exact ((Finset.mem_sdiff.mp hb).2 (shared (Finset.mem_sdiff.mp hb).1)).elim
    · refine ⟨fun _ => 0, ?_, ?_⟩
      · intro _ _ b hb
        exact ((Finset.mem_sdiff.mp hb).2 (shared (Finset.mem_sdiff.mp hb).1)).elim
      · intro a ha _ _
        exact ((Finset.mem_sdiff.mp ha).2 (shared (Finset.mem_sdiff.mp ha).1)).elim

/-- A chosen common shortlist of exact width k, independent of either query. -/
def SharedList (pool A B : Finset I) (k : ℕ) (T : Finset I) : Prop :=
  T ⊆ pool ∧ T.card = k ∧ A ⊆ T ∧ B ⊆ T

/-- Capacity alone gives the exact criterion for an unconstrained shared shortlist. -/
theorem shared_list_iff_union_capacity (pool A B : Finset I) (k : ℕ)
    (ha : A ⊆ pool) (hb : B ⊆ pool) :
    (∃ T, SharedList pool A B k T) ↔ (A ∪ B).card ≤ k ∧ k ≤ pool.card := by
  constructor
  · rintro ⟨T, subset, size, haT, hbT⟩
    exact ⟨size ▸ Finset.card_le_card (Finset.union_subset haT hbT),
      size ▸ Finset.card_le_card subset⟩
  · rintro ⟨amount, fits⟩
    obtain ⟨T, hUT, hTP, hcard⟩ :=
      Finset.exists_subsuperset_card_eq (Finset.union_subset ha hb) amount fits
    exact ⟨T, hTP, hcard, Finset.subset_union_left.trans hUT, Finset.subset_union_right.trans hUT⟩

/-- In a tie-free realization, every selected item outscores every omitted pool item. -/
def StrictTop (pool T : Finset I) (score : I → ℕ) : Prop :=
  Set.InjOn score (pool : Set I) ∧
    ∀ i ∈ T, ∀ j ∈ pool \ T, score j < score i

/-- Boost selected ordinals above the entire original contiguous range. -/
def promotedOrdinal (pool T : Finset I) (ordinal : I → ℕ) (i : I) : ℕ :=
  if i ∈ T then pool.card + ordinal i else ordinal i

theorem promoted_ordinal_is_strict_top
    (pool T : Finset I) (ordinal : I → ℕ)
    (injective : Set.InjOn ordinal (pool : Set I))
    (hord : ∀ i ∈ pool, ordinal i < pool.card) :
    StrictTop pool T (promotedOrdinal pool T ordinal) := by
  constructor
  · intro i hi j hj equal
    change i ∈ pool at hi
    change j ∈ pool at hj
    unfold promotedOrdinal at equal
    by_cases hit : i ∈ T <;> by_cases hjt : j ∈ T
    · simp only [if_pos hit, if_pos hjt] at equal
      exact injective hi hj (Nat.add_left_cancel equal)
    · simp only [if_pos hit, if_neg hjt] at equal
      have := hord j hj
      omega
    · simp only [if_neg hit, if_pos hjt] at equal
      have := hord i hi
      omega
    · simp only [if_neg hit, if_neg hjt] at equal
      exact injective hi hj equal
  · intro i hi j hj
    obtain ⟨inPool, notChosen⟩ := Finset.mem_sdiff.mp hj
    unfold promotedOrdinal
    rw [if_pos hi, if_neg notChosen]
    exact (hord j inPool).trans_le (Nat.le_add_right _ _)

/-- The exact capacity criterion still holds when one common tie-free score must realize the list. -/
theorem shared_tie_free_top_k_iff_union_capacity (pool A B : Finset I) (k : ℕ)
    (ha : A ⊆ pool) (hb : B ⊆ pool) (ordinal : I → ℕ)
    (injective : Set.InjOn ordinal (pool : Set I))
    (hord : ∀ i ∈ pool, ordinal i < pool.card) :
    (∃ T : Finset I, ∃ score : I → ℕ, SharedList pool A B k T ∧ StrictTop pool T score) ↔
      (A ∪ B).card ≤ k ∧ k ≤ pool.card := by
  constructor
  · rintro ⟨T, _, valid, _⟩
    exact (shared_list_iff_union_capacity pool A B k ha hb).mp ⟨T, valid⟩
  · intro fit
    obtain ⟨T, valid⟩ := (shared_list_iff_union_capacity pool A B k ha hb).mpr fit
    exact ⟨T, promotedOrdinal pool T ordinal, valid,
      promoted_ordinal_is_strict_top pool T ordinal injective hord⟩

/-- A twin must reserve one slot per required evidence identity plus every unique twin record. -/
theorem exact_union_capacity_from_exclusive_count (A B : Finset I) :
    (A ∪ B).card = A.card + (B \ A).card := by
  rw [Finset.union_comm, ← Finset.card_sdiff_add_card, Nat.add_comm]

/-- Even a single demanded record outside a full first support breaks the joint top-k budget. -/
theorem top_k_filled_by_one_support_cannot_include_extra_other
    (pool A B : Finset I) (k : ℕ) (ha : A ⊆ pool) (hb : B ⊆ pool)
    (fills : A.card = k) (extra : (B \ A).Nonempty) :
    ¬ ∃ T, SharedList pool A B k T := by
  intro shared
  have cap := ((shared_list_iff_union_capacity pool A B k ha hb).mp shared).1
  rw [exact_union_capacity_from_exclusive_count, fills] at cap
  have hpositive := Finset.card_pos.mpr extra
  omega

end KAM.TwinSupport

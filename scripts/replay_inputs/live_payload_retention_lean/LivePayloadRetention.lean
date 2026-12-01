import BitemporalPayloadCapacity

/-! Which original rows are necessary through a bounded knowledge time. -/

namespace KAM.LivePayloadRetention

open KAM.BitemporalPayloadCapacity

variable {Value : Type*}

def witnessedThrough (history : List (Record Value)) (latest : ℤ) (index : ℕ) : Prop :=
  ∃ known ≤ latest, full history known (index + 1) ≠ full history known index

noncomputable def neededThrough (history : List (Record Value)) (latest : ℤ) : Finset ℕ := by
  classical
  exact (Finset.range history.length).filter (witnessedThrough history latest)

theorem mem_neededThrough {history : List (Record Value)} {latest : ℤ} {index : ℕ} :
    index ∈ neededThrough history latest ↔ index < history.length ∧ witnessedThrough history latest index := by
  classical
  simp [neededThrough]

def preservesThrough (history : List (Record Value)) (kept : Finset ℕ) (latest : ℤ) : Prop :=
  ∀ count ≤ history.length, ∀ known ≤ latest,
    KAM.BitemporalPayloadCapacity.read history kept known count = full history known count

theorem neededThrough_subset_of_preserves {history : List (Record Value)} {latest : ℤ} {kept : Finset ℕ}
    (correct : preservesThrough history kept latest) : neededThrough history latest ⊆ kept := by
  intro index member
  by_contra omitted
  obtain ⟨inside, known, bounded, different⟩ := mem_neededThrough.mp member
  have previous := correct index inside.le known bounded
  have current := correct (index + 1) inside known bounded
  rw [KAM.BitemporalPayloadCapacity.read, if_neg omitted, previous] at current
  exact different current.symm

theorem preservesThrough_of_contains {history : List (Record Value)} {latest : ℤ} {kept : Finset ℕ}
    (contains : neededThrough history latest ⊆ kept) : preservesThrough history kept latest := by
  intro count
  induction count with
  | zero =>
    intro _ _ _
    rfl
  | succ index ih =>
    intro legal known bounded
    have inside : index < history.length := legal
    have earlier := ih inside.le known bounded
    by_cases retained : index ∈ kept
    · rw [KAM.BitemporalPayloadCapacity.read, if_pos retained, full_succ inside, earlier]
    · rw [KAM.BitemporalPayloadCapacity.read, if_neg retained, earlier]
      by_contra differs
      exact retained (contains (mem_neededThrough.mpr ⟨inside, known, bounded, Ne.symm differs⟩))

theorem exact_subset_through_iff {history : List (Record Value)} {latest : ℤ} {kept : Finset ℕ} :
    preservesThrough history kept latest ↔ neededThrough history latest ⊆ kept :=
  ⟨neededThrough_subset_of_preserves, preservesThrough_of_contains⟩

theorem unique_minimum_through {history : List (Record Value)} {latest : ℤ} {kept : Finset ℕ}
    (correct : preservesThrough history kept latest) :
    (neededThrough history latest).card ≤ kept.card ∧
      (kept.card = (neededThrough history latest).card ↔ kept = neededThrough history latest) := by
  have inclusion := neededThrough_subset_of_preserves correct
  exact ⟨Finset.card_le_card inclusion,
    fun same => (Finset.eq_of_subset_of_card_le inclusion (Nat.le_of_eq same)).symm,
    congrArg Finset.card⟩

theorem necessary_set_can_only_grow {history : List (Record Value)} {old new : ℤ} (ordered : old ≤ new) :
    neededThrough history old ⊆ neededThrough history new := by
  intro i member
  obtain ⟨legal, known, bounded, differs⟩ := mem_neededThrough.mp member
  exact mem_neededThrough.mpr ⟨legal, known, bounded.trans ordered, differs⟩

theorem needed_through_in_full_minimum {history : List (Record Value)} {latest : ℤ} :
    neededThrough history latest ⊆ required history := by
  intro i member
  obtain ⟨legal, known, _, differs⟩ := mem_neededThrough.mp member
  exact (required_iff_full_differs legal).mpr ⟨known, differs⟩

def prefixComplete (history : List (Record Value)) (count : ℕ) (latest : ℤ) : Prop :=
  ∀ ⦃i : ℕ⦄ ⦃row : Record Value⦄, i < count → history[i]? = some row → row.arrived ≤ latest

theorem full_stable_after_prefix_complete {history : List (Record Value)} {latest later : ℤ} {count : ℕ}
    (legal : count ≤ history.length) (complete : prefixComplete history count latest)
    (ordered : latest ≤ later) :
    full history later count = full history latest count := by
  induction count with
  | zero => rfl
  | succ i ih =>
    have inside : i < history.length := legal
    have completeEarlier : prefixComplete history i latest := by
      intro _ _ pos picked
      exact complete (Nat.lt_trans pos (Nat.lt_succ_self _)) picked
    rw [full_succ inside, full_succ inside, ih inside.le completeEarlier]
    have seen : observed history i later = observed history i latest := by
      cases atRow : history[i]? with
      | none => simp [observed, atRow]
      | some row =>
        have arrived := complete (Nat.lt_succ_self _) atRow
        simp [observed, atRow, arrived, arrived.trans ordered]
    rw [seen]

theorem full_minimum_membership_settled_at_prefix_complete {history : List (Record Value)}
    {index : ℕ} {latest : ℤ} (legal : index < history.length)
    (complete : prefixComplete history (index + 1) latest) :
    index ∈ neededThrough history latest ↔ index ∈ required history := by
  refine ⟨fun member => needed_through_in_full_minimum member, ?_⟩
  intro member
  obtain ⟨witness, different⟩ := (required_iff_full_differs legal).mp member
  by_cases bound : witness ≤ latest
  · exact mem_neededThrough.mpr ⟨legal, witness, bound, different⟩
  · have after : latest ≤ witness := (lt_of_not_ge bound).le
    have earlierComplete : prefixComplete history index latest := by
      intro _ _ pos picked
      exact complete (Nat.lt_trans pos (Nat.lt_succ_self _)) picked
    rw [full_stable_after_prefix_complete legal complete after,
      full_stable_after_prefix_complete legal.le earlierComplete after] at different
    exact mem_neededThrough.mpr ⟨legal, latest, le_rfl, different⟩

theorem same_past_queries_same_minimum {first second : List (Record Value)} {latest : ℤ}
    (lengths : first.length = second.length)
    (equal : ∀ count ≤ first.length, ∀ known ≤ latest,
      full first known count = full second known count) :
    neededThrough first latest = neededThrough second latest := by
  ext index
  rw [mem_neededThrough, mem_neededThrough, ← lengths]
  constructor
  · rintro ⟨legal, known, bounded, different⟩
    refine ⟨legal, known, bounded, ?_⟩
    simpa only [← equal (index + 1) legal known bounded, ← equal index legal.le known bounded] using different
  · rintro ⟨legal, known, bounded, different⟩
    refine ⟨legal, known, bounded, ?_⟩
    simpa only [equal (index + 1) legal known bounded, equal index legal.le known bounded] using different

def latePredecessor (lastArrival : ℤ) : List (Record ℕ) :=
  [⟨0, 0⟩, ⟨1, 1⟩, ⟨lastArrival, 0⟩]

theorem redundant_row_becomes_necessary :
    2 ∉ neededThrough (latePredecessor 0) 0 ∧
    2 ∈ neededThrough (latePredecessor 0) 1 := by
  constructor
  · intro member
    obtain ⟨_, k, bounded, differs⟩ := mem_neededThrough.mp member
    by_cases known : 0 ≤ k
    · have same : k = 0 := le_antisymm bounded known
      subst k
      exact differs (by decide)
    · have before : ¬ (1 : ℤ) ≤ k := fun y => known ((by decide : (0 : ℤ) ≤ 1).trans y)
      exact differs (by simp [full, KAM.BitemporalPayloadCapacity.read, observed, latePredecessor, known, before])
  · exact mem_neededThrough.mpr ⟨by decide, 1, le_rfl, by decide⟩

theorem previously_indistinguishable_query_histories :
    (∀ count ≤ 3, ∀ known : ℤ, known ≤ 0 →
      full (latePredecessor 0) known count = full (latePredecessor 2) known count) ∧
    full (latePredecessor 0) 1 3 ≠ full (latePredecessor 2) 1 3 := by
  refine ⟨?_, by decide⟩
  intro count bounded known before
  have atMostTwo : ¬ (2 : ℤ) ≤ known := by omega
  have atMostOne : ¬ (1 : ℤ) ≤ known := by omega
  have four : count = 0 ∨ count = 1 ∨ count = 2 ∨ count = 3 := by omega
  rcases four with rfl | rfl | rfl | rfl <;>
    simp [full, KAM.BitemporalPayloadCapacity.read, observed, latePredecessor, atMostTwo, atMostOne]

theorem previously_identical_minimum_cannot_determine_later_query :
    neededThrough (latePredecessor 0) 0 = neededThrough (latePredecessor 2) 0 ∧
    full (latePredecessor 0) 1 3 ≠ full (latePredecessor 2) 1 3 :=
  ⟨same_past_queries_same_minimum rfl previously_indistinguishable_query_histories.1,
    previously_indistinguishable_query_histories.2⟩

end KAM.LivePayloadRetention

import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.SDiff

/-!
A finite completion model for source-scoped ownership. Definite owners are
included in every completion. Every subset of unresolved admissible owners
may be included. Temporal conclusions refer to the two declared cutoffs.
-/

namespace KAM.TemporalPartialOwnership

variable {Owner : Type*} [DecidableEq Owner]

def Completion (definite unresolved actual : Finset Owner) : Prop :=
  definite ⊆ actual ∧ actual ⊆ definite ∪ unresolved

theorem lower_completion (D U : Finset Owner) : Completion D U D :=
  ⟨Finset.Subset.refl _, Finset.subset_union_left⟩

theorem upper_completion (D U : Finset Owner) : Completion D U (D ∪ U) :=
  ⟨Finset.subset_union_left, Finset.Subset.refl _⟩

/-- Each independently chosen subset of the unresolved owners gives a completion. -/
theorem completion_iff_chosen_subset (D U C : Finset Owner) :
    Completion D U C ↔ ∃ S : Finset Owner, S ⊆ U ∧ C = D ∪ S := by
  constructor
  · intro done
    refine ⟨C \ D, ?_, (Finset.union_sdiff_of_subset done.1).symm⟩
    intro x hx
    obtain ⟨included, extra⟩ := Finset.mem_sdiff.mp hx
    exact (Finset.mem_union.mp (done.2 included)).resolve_left extra
  · rintro ⟨S, chosen, rfl⟩
    exact ⟨Finset.subset_union_left, Finset.union_subset_union (Finset.Subset.refl _) chosen⟩

theorem guaranteed_member_iff (D U : Finset Owner) (x : Owner) :
    (∀ C, Completion D U C → x ∈ C) ↔ x ∈ D := by
  refine ⟨fun all => all D (lower_completion D U), ?_⟩
  exact fun definite _ done => done.1 definite

theorem guaranteed_not_member_iff (D U : Finset Owner) (x : Owner) :
    (∀ C, Completion D U C → x ∉ C) ↔ x ∉ D ∪ U := by
  refine ⟨fun all => all (D ∪ U) (upper_completion D U), ?_⟩
  exact fun outside _ done included => outside (done.2 included)

theorem guaranteed_absent_iff (D U : Finset Owner) :
    (∀ C, Completion D U C → C = ∅) ↔ D ∪ U = ∅ := by
  refine ⟨fun all => all (D ∪ U) (upper_completion D U), ?_⟩
  intro empty C done
  apply Finset.eq_empty_iff_forall_notMem.mpr
  intro x hx
  have outside := done.2 hx
  rw [empty] at outside
  exact Finset.notMem_empty x outside

theorem possible_absent_iff (D U : Finset Owner) :
    (∃ C, Completion D U C ∧ C = ∅) ↔ D = ∅ := by
  constructor
  · rintro ⟨C, done, rfl⟩
    apply Finset.eq_empty_iff_forall_notMem.mpr
    exact fun x hx => Finset.notMem_empty x (done.1 hx)
  · intro empty
    exact ⟨D, lower_completion D U, empty⟩

/-- All completions give a particular owner set exactly when the lower set
equals that set and there are no additional unresolved owners. -/
theorem guaranteed_exact_iff (D U target : Finset Owner) (separate : Disjoint D U) :
    (∀ C, Completion D U C → C = target) ↔ D = target ∧ U = ∅ := by
  constructor
  · intro all
    have lower := all D (lower_completion D U)
    have upper := all (D ∪ U) (upper_completion D U)
    have contained : U ⊆ D := by
      intro x hx
      have possible := Finset.mem_union_right D hx
      rwa [upper, ← lower] at possible
    refine ⟨lower, Finset.eq_empty_iff_forall_notMem.mpr ?_⟩
    exact fun x hx => Finset.disjoint_left.mp separate (contained hx) hx
  · rintro ⟨same, empty⟩ C done
    have closed : D ∪ U = D := by simp [empty]
    have contained : C ⊆ D := by rw [← closed]; exact done.2
    exact (Finset.Subset.antisymm contained done.1).trans same

theorem guaranteed_singleton_iff (D U : Finset Owner) (x : Owner) (separate : Disjoint D U) :
    (∀ C, Completion D U C → C = {x}) ↔ D = {x} ∧ U = ∅ :=
  guaranteed_exact_iff D U {x} separate

theorem possible_singleton_iff (D U : Finset Owner) (x : Owner) :
    (∃ C, Completion D U C ∧ C = {x}) ↔ D ⊆ {x} ∧ x ∈ D ∪ U := by
  constructor
  · rintro ⟨C, done, rfl⟩
    exact ⟨done.1, done.2 (Finset.mem_singleton_self x)⟩
  · rintro ⟨lower, upper⟩
    exact ⟨{x}, ⟨lower, Finset.singleton_subset_iff.mpr upper⟩, rfl⟩

theorem guaranteed_ambiguous_iff (D U : Finset Owner) :
    (∀ C, Completion D U C → 2 ≤ C.card) ↔ 2 ≤ D.card := by
  refine ⟨fun all => all D (lower_completion D U), ?_⟩
  exact fun many _ done => many.trans (Finset.card_le_card done.1)

theorem possible_ambiguous_iff (D U : Finset Owner) :
    (∃ C, Completion D U C ∧ 2 ≤ C.card) ↔ 2 ≤ (D ∪ U).card := by
  constructor
  · rintro ⟨C, done, many⟩
    exact many.trans (Finset.card_le_card done.2)
  · exact fun many => ⟨D ∪ U, upper_completion D U, many⟩

/-- The two extreme completions witness precisely when ambiguity is unresolved. -/
theorem ambiguity_unresolved_iff (D U : Finset Owner) :
    (∃ C E, Completion D U C ∧ Completion D U E ∧ C.card ≤ 1 ∧ 2 ≤ E.card) ↔
      D.card ≤ 1 ∧ 2 ≤ (D ∪ U).card := by
  constructor
  · rintro ⟨C, E, doneC, doneE, small, large⟩
    exact ⟨(Finset.card_le_card doneC.1).trans small, large.trans (Finset.card_le_card doneE.2)⟩
  · exact fun ⟨small, large⟩ =>
      ⟨D, D ∪ U, lower_completion D U, upper_completion D U, small, large⟩

theorem unresolved_owner_toggle (D U : Finset Owner) (separate : Disjoint D U) (y : Owner)
    (unresolved : y ∈ U) :
    Completion D U D ∧ Completion D U (insert y D) ∧ y ∉ D ∧ y ∈ insert y D := by
  have chosen : ({y} : Finset Owner) ⊆ U := Finset.singleton_subset_iff.mpr unresolved
  have added : Completion D U (D ∪ {y}) :=
    (completion_iff_chosen_subset D U (D ∪ {y})).mpr ⟨{y}, chosen, rfl⟩
  refine ⟨lower_completion D U, ?_, ?_, Finset.mem_insert_self y D⟩
  · simpa [Finset.union_comm] using added
  · intro hy
    exact Finset.disjoint_left.mp separate hy unresolved

theorem owner_set_unresolved_iff (D U : Finset Owner) (separate : Disjoint D U) :
    (∃ C E, Completion D U C ∧ Completion D U E ∧ C ≠ E) ↔ U.Nonempty := by
  constructor
  · rintro ⟨C, E, doneC, doneE, different⟩
    apply Finset.nonempty_iff_ne_empty.mpr
    intro empty
    have exactSet := (guaranteed_exact_iff D U D separate).mpr ⟨rfl, empty⟩
    exact different ((exactSet C doneC).trans (exactSet E doneE).symm)
  · rintro ⟨y, unresolved⟩
    obtain ⟨doneD, doneWith, absent, present⟩ := unresolved_owner_toggle D U separate y unresolved
    exact ⟨D, insert y D, doneD, doneWith, fun same => absent (same.symm ▸ present)⟩

/-- One admissible but unresolved owner can mean either absence or a singleton. -/
theorem absent_or_singleton_witness (x : Owner) :
    Completion ∅ ({x} : Finset Owner) ∅ ∧ Completion ∅ {x} {x} := by
  exact ⟨lower_completion _ _, by simpa using upper_completion (∅ : Finset Owner) {x}⟩

section TwoCutoffs

def OneToTwo (x y : Owner) (early late : Finset Owner) : Prop :=
  x ≠ y ∧ early = {x} ∧ late = {x, y}

theorem one_to_two_relative_addition {x y : Owner} {early late : Finset Owner}
    (transition : OneToTwo x y early late) :
    early.card = 1 ∧ late.card = 2 ∧ x ∈ early ∧ x ∈ late ∧ y ∉ early ∧ y ∈ late := by
  obtain ⟨different, rfl, rfl⟩ := transition
  simp [different, different.symm]

/-- A scoped membership addition can be guaranteed without exact owner counts. -/
theorem guaranteed_relative_addition_iff (D₀ U₀ D₁ U₁ : Finset Owner) (y : Owner) :
    (∀ early late, Completion D₀ U₀ early → Completion D₁ U₁ late →
      y ∉ early ∧ y ∈ late) ↔ y ∉ D₀ ∪ U₀ ∧ y ∈ D₁ := by
  constructor
  · intro all
    exact all _ _ (upper_completion D₀ U₀) (lower_completion D₁ U₁)
  · intro ⟨priorExcluded, laterDefinite⟩ early late doneEarly doneLate
    exact ⟨fun priorPresent => priorExcluded (doneEarly.2 priorPresent), doneLate.1 laterDefinite⟩

/-- The exact same named 1-to-2 transition is guaranteed over all completion pairs
precisely when both enumerated owner sets are fixed. -/
theorem guaranteed_one_to_two_iff (D₀ U₀ D₁ U₁ : Finset Owner) (x y : Owner)
    (different : x ≠ y) (separateEarly : Disjoint D₀ U₀) (separateLate : Disjoint D₁ U₁) :
    (∀ early late, Completion D₀ U₀ early → Completion D₁ U₁ late →
      OneToTwo x y early late) ↔
        (D₀ = {x} ∧ U₀ = ∅) ∧ (D₁ = {x, y} ∧ U₁ = ∅) := by
  rw [← guaranteed_exact_iff D₀ U₀ {x} separateEarly,
    ← guaranteed_exact_iff D₁ U₁ {x, y} separateLate]
  constructor
  · intro all
    exact ⟨fun early done => (all early D₁ done (lower_completion D₁ U₁)).2.1,
      fun late done => (all D₀ late (lower_completion D₀ U₀) done).2.2⟩
  · intro ⟨first, second⟩ early late doneEarly doneLate
    exact ⟨different, first early doneEarly, second late doneLate⟩

/-- With y unresolved at the early cutoff, both an addition and an already-present
explanation fit the same later pair, even when ownership can only grow. -/
theorem unresolved_earlier_addition_counterexample (x y : Owner) (different : x ≠ y) :
    let D₀ : Finset Owner := {x}
    let U₀ : Finset Owner := {y}
    let D₁ : Finset Owner := {x, y}
    Disjoint D₀ U₀ ∧ Completion D₀ U₀ {x} ∧ Completion D₀ U₀ D₁ ∧
      Completion D₁ ∅ D₁ ∧ D₀ ⊆ D₁ ∧ D₁ ⊆ D₁ ∧
      OneToTwo x y {x} D₁ ∧ ¬ OneToTwo x y D₁ D₁ := by
  dsimp only
  have union : ({x} : Finset Owner) ∪ {y} = {x, y} := by
    ext z
    simp [or_comm]
  have pairNotSingleton : ({x, y} : Finset Owner) ≠ {x} := by
    intro same
    have present : y ∈ ({x, y} : Finset Owner) := by simp
    rw [same, Finset.mem_singleton] at present
    exact different present.symm
  refine ⟨by simpa using different.symm, lower_completion _ _, ?_, lower_completion _ _, by simp,
    Finset.Subset.refl _, ⟨different, rfl, rfl⟩, ?_⟩
  · rw [← union]
    exact upper_completion _ _
  · exact fun alleged => pairNotSingleton alleged.2.1

end TwoCutoffs

end KAM.TemporalPartialOwnership

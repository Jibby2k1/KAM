import Mathlib.Data.Finset.Max
import Mathlib.Data.Finset.Filter
import Mathlib.Data.Finset.Union

/-! Which prefix-change predicates can move after an atomic arrival batch. -/

namespace KAM.LiveReleaseUpdate

def IsPrevious (visible : Finset ℕ) (index previous : ℕ) : Prop :=
  previous ∈ visible ∧ previous < index ∧
    ∀ row ∈ visible, row < index → row ≤ previous

theorem previous_unique {visible : Finset ℕ} {index before after : ℕ}
    (x : IsPrevious visible index before) (y : IsPrevious visible index after) :
    before = after :=
  le_antisymm (y.2.2 _ x.1 x.2.1) (x.2.2 _ y.1 y.2.1)

theorem previous_exists_of_earlier {visible : Finset ℕ} {index row : ℕ}
    (present : row ∈ visible) (earlier : row < index) :
    ∃ previous, IsPrevious visible index previous := by
  let candidates := visible.filter (· < index)
  have nonempty : candidates.Nonempty := ⟨row, Finset.mem_filter.mpr ⟨present, earlier⟩⟩
  have max := Finset.max'_mem candidates nonempty
  obtain ⟨active, less⟩ := Finset.mem_filter.mp max
  refine ⟨candidates.max' nonempty, active, less, ?_⟩
  intro i member older
  exact Finset.le_max' candidates i (Finset.mem_filter.mpr ⟨member, older⟩)

noncomputable def previous (visible : Finset ℕ) (index : ℕ) : Option ℕ := by
  classical
  exact if h : ∃ prior, IsPrevious visible index prior then some (Classical.choose h) else none

theorem previous_eq_some_iff {visible : Finset ℕ} {index prior : ℕ} :
    previous visible index = some prior ↔ IsPrevious visible index prior := by
  classical
  unfold previous
  split
  · rename_i found
    have selected := Classical.choose_spec found
    constructor
    · intro eq
      rw [← Option.some.inj eq]
      exact selected
    · intro expected
      exact congrArg some (previous_unique selected expected)
  · rename_i absent
    constructor
    · intro impossible
      cases impossible
    · intro found
      exact False.elim (absent ⟨prior, found⟩)

theorem previous_eq_none_iff {visible : Finset ℕ} {index : ℕ} :
    previous visible index = none ↔ ¬∃ prior, IsPrevious visible index prior := by
  classical
  unfold previous
  split <;> simp_all

def affected (visible incoming : Finset ℕ) (index : ℕ) : Prop :=
  index ∈ incoming ∨ ∃ prior ∈ incoming, IsPrevious (visible ∪ incoming) index prior

theorem new_predecessor_already_visible_if_unaffected {visible incoming : Finset ℕ} {index prior : ℕ}
    (skip : ¬affected visible incoming index)
    (found : IsPrevious (visible ∪ incoming) index prior) :
    IsPrevious visible index prior := by
  have present : prior ∈ visible := by
    rcases Finset.mem_union.mp found.1 with old | arriving
    · exact old
    · exact False.elim (skip (Or.inr ⟨prior, arriving, found⟩))
  exact ⟨present, found.2.1, fun i hi older => found.2.2 i (Finset.mem_union_left _ hi) older⟩

theorem previous_eq_unaffected {visible incoming : Finset ℕ} {index : ℕ}
    (skip : ¬affected visible incoming index) :
    previous (visible ∪ incoming) index = previous visible index := by
  by_cases hasPrevious : ∃ prior, IsPrevious (visible ∪ incoming) index prior
  · rcases hasPrevious with ⟨prior, found⟩
    rw [previous_eq_some_iff.mpr found,
      previous_eq_some_iff.mpr (new_predecessor_already_visible_if_unaffected skip found)]
  · have notBefore : ¬∃ prior, IsPrevious visible index prior := by
      rintro ⟨prior, earlier⟩
      exact hasPrevious (previous_exists_of_earlier (Finset.mem_union_left _ earlier.1) earlier.2.1)
    rw [previous_eq_none_iff.mpr hasPrevious, previous_eq_none_iff.mpr notBefore]

theorem at_most_one_visible_successor {visible : Finset ℕ} {earlier left right : ℕ}
    (leftVisible : left ∈ visible) (rightVisible : right ∈ visible)
    (first : IsPrevious visible left earlier) (second : IsPrevious visible right earlier) :
    left = right := by
  apply le_antisymm
  · by_contra different
    have smaller := lt_of_not_ge different
    exact (not_le_of_gt second.2.1) (first.2.2 _ rightVisible smaller)
  · by_contra different
    have smaller := lt_of_not_ge different
    exact (not_le_of_gt first.2.1) (second.2.2 _ leftVisible smaller)

variable {Payload : Type*}

def isWitness (payload : ℕ → Payload) (visible : Finset ℕ) (index : ℕ) : Prop :=
  index ∈ visible ∧ (previous visible index).map payload ≠ some (payload index)

theorem current_witness_unchanged_if_unaffected {payload : ℕ → Payload} {visible incoming : Finset ℕ}
    {index : ℕ} (skip : ¬affected visible incoming index) :
    isWitness payload (visible ∪ incoming) index ↔ isWitness payload visible index := by
  have stable := previous_eq_unaffected skip
  have oldOnly : index ∈ visible ∪ incoming ↔ index ∈ visible := by
    simp [Finset.mem_union, show index ∉ incoming from fun member => skip (Or.inl member)]
  simp only [isWitness, oldOnly, stable]

noncomputable def updateByScan (payload : ℕ → Payload) (visible incoming witnessed : Finset ℕ) : Finset ℕ := by
  classical
  exact witnessed ∪ (visible ∪ incoming).filter (isWitness payload (visible ∪ incoming))

noncomputable def updateAffected (payload : ℕ → Payload) (visible incoming witnessed : Finset ℕ) : Finset ℕ := by
  classical
  exact witnessed ∪ (visible ∪ incoming).filter
    (fun index => affected visible incoming index ∧ isWitness payload (visible ∪ incoming) index)

theorem exact_atomic_update (payload : ℕ → Payload) (visible incoming witnessed : Finset ℕ)
    (oldWitnessesRecorded : ∀ index, isWitness payload visible index → index ∈ witnessed) :
    updateAffected payload visible incoming witnessed = updateByScan payload visible incoming witnessed := by
  classical
  ext index
  simp only [updateAffected, updateByScan, Finset.mem_union, Finset.mem_filter]
  constructor
  · rintro (earlier | ⟨arrived, _, now⟩)
    · exact Or.inl earlier
    · exact Or.inr ⟨arrived, now⟩
  · rintro (earlier | ⟨arrived, now⟩)
    · exact Or.inl earlier
    · by_cases changes : affected visible incoming index
      · exact Or.inr ⟨arrived, changes, now⟩
      · exact Or.inl (oldWitnessesRecorded index ((current_witness_unchanged_if_unaffected changes).mp now))

structure State where
  visible : Finset ℕ
  witnessed : Finset ℕ

def recordsCurrent (payload : ℕ → Payload) (state : State) : Prop :=
  ∀ index, isWitness payload state.visible index → index ∈ state.witnessed

noncomputable def stepWithScan (payload : ℕ → Payload) (state : State) (incoming : Finset ℕ) : State :=
  ⟨state.visible ∪ incoming, updateByScan payload state.visible incoming state.witnessed⟩

noncomputable def stepWithLocal (payload : ℕ → Payload) (state : State) (incoming : Finset ℕ) : State :=
  ⟨state.visible ∪ incoming, updateAffected payload state.visible incoming state.witnessed⟩

theorem scan_step_records_current (payload : ℕ → Payload) (state : State) (incoming : Finset ℕ) :
    recordsCurrent payload (stepWithScan payload state incoming) := by
  classical
  intro i hit
  exact Finset.mem_union_right _ (Finset.mem_filter.mpr ⟨hit.1, hit⟩)

theorem local_step_matches_scan (payload : ℕ → Payload) (state : State) (incoming : Finset ℕ)
    (correct : recordsCurrent payload state) :
    stepWithLocal payload state incoming = stepWithScan payload state incoming := by
  simp only [stepWithLocal, stepWithScan, exact_atomic_update payload state.visible incoming state.witnessed correct]

theorem release_prefix_growth_exact (payload : ℕ → Payload) (arrivals : List (Finset ℕ)) (state : State)
    (correct : recordsCurrent payload state) :
    arrivals.foldl (stepWithLocal payload) state = arrivals.foldl (stepWithScan payload) state := by
  induction arrivals generalizing state with
  | nil => rfl
  | cons batch later ih =>
    simp only [List.foldl_cons, local_step_matches_scan payload state batch correct]
    exact ih _ (scan_step_records_current payload state batch)

end KAM.LiveReleaseUpdate

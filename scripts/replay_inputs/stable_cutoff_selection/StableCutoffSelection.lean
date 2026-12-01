import Mathlib.Data.Finset.Sort
import Mathlib.Data.List.TakeDrop

/-! Exact cutoff selection with original ordinal as the score-tie key.

The finite universe contains unique ordinals. Scores lie in a linear order.
An upstream cutoff is assumed to bracket the desired count exactly. The
results concern exact comparisons and the resulting membership and order.
-/

namespace KAM.StableCutoffSelection

variable {S : Type*} [LinearOrder S]

def before (score : ℕ → S) (i j : ℕ) : Prop :=
  score j < score i ∨ (score i = score j ∧ i < j)

def beforeOrEqual (score : ℕ → S) (i j : ℕ) : Prop := i = j ∨ before score i j

private theorem before_irrefl (score : ℕ → S) (i : ℕ) : ¬ before score i i := by
  rintro (h | ⟨_, h⟩) <;> exact lt_irrefl _ h

private theorem before_trans (score : ℕ → S) {a b c : ℕ}
    (ab : before score a b) (bc : before score b c) : before score a c := by
  rcases ab with h | ⟨h, ordinal⟩
  · rcases bc with h' | ⟨h', _⟩
    · exact Or.inl (h'.trans h)
    · exact Or.inl (by simpa only [← h'] using h)
  · rcases bc with h' | ⟨h', ordinal'⟩
    · exact Or.inl (by simpa only [h] using h')
    · exact Or.inr ⟨h.trans h', ordinal.trans ordinal'⟩

instance (score : ℕ → S) : DecidableRel (beforeOrEqual score) :=
  fun _ _ => by unfold beforeOrEqual before; infer_instance

instance (score : ℕ → S) : IsTrans ℕ (beforeOrEqual score) where
  trans a b c ab bc := by
    rcases ab with rfl | ab
    · exact bc
    · rcases bc with rfl | bc
      · exact Or.inr ab
      · exact Or.inr (before_trans score ab bc)

instance (score : ℕ → S) : IsAntisymm ℕ (beforeOrEqual score) where
  antisymm a b ab ba := by
    rcases ab with h | ab
    · exact h
    · rcases ba with h | ba
      · exact h.symm
      · exact (before_irrefl score a (before_trans score ab ba)).elim

instance (score : ℕ → S) : IsTotal ℕ (beforeOrEqual score) where
  total a b := by
    rcases lt_trichotomy (score a) (score b) with lower | equal | higher
    · exact Or.inr (Or.inr (Or.inl lower))
    · rcases lt_trichotomy a b with first | same | second
      · exact Or.inl (Or.inr (Or.inr ⟨equal, first⟩))
      · exact Or.inl (Or.inl same)
      · exact Or.inr (Or.inr (Or.inr ⟨equal.symm, second⟩))
    · exact Or.inl (Or.inr (Or.inl higher))

def ordinalPrefix (eligible : Finset ℕ) (m : ℕ) : Finset ℕ :=
  ((eligible.sort (· ≤ ·)).take m).toFinset

def above (eligible : Finset ℕ) (score : ℕ → S) (cutoff : S) : Finset ℕ :=
  eligible.filter fun i => cutoff < score i

def tied (eligible : Finset ℕ) (score : ℕ → S) (cutoff : S) : Finset ℕ :=
  eligible.filter fun i => score i = cutoff

def cutoffTop (eligible : Finset ℕ) (score : ℕ → S) (cutoff : S) (k : ℕ) : Finset ℕ :=
  (above eligible score cutoff) ∪ ordinalPrefix (tied eligible score cutoff) (k - (above eligible score cutoff).card)

def stableSort (eligible : Finset ℕ) (score : ℕ → S) : List ℕ :=
  eligible.sort (beforeOrEqual score)

/-- With identical scores the rule reduces to the earliest input ordinals. -/
theorem equal_scores_choose_earliest (eligible : Finset ℕ) (cutoff : S) (k : ℕ) :
    cutoffTop eligible (fun _ => cutoff) cutoff k = ordinalPrefix eligible k := by
  simp [cutoffTop, above, tied]

private theorem ordinal_prefix_subset (eligible : Finset ℕ) (m : ℕ) :
    ordinalPrefix eligible m ⊆ eligible := by
  intro i hi
  apply (Finset.mem_sort (· ≤ ·)).mp
  exact List.mem_of_mem_take (List.mem_toFinset.mp hi)

/-- The earliest retained ordinals precede every later omitted ordinal. -/
theorem ordinal_prefix_precedes_remaining (eligible : Finset ℕ) (m i j : ℕ)
    (hkeep : i ∈ ordinalPrefix eligible m) (hj : j ∈ eligible)
    (hdrop : j ∉ ordinalPrefix eligible m) : i < j := by
  let l := eligible.sort (· ≤ ·)
  have hsort : (l.take m ++ l.drop m).Pairwise (· < ·) := by
    rw [List.take_append_drop]
    exact Finset.sort_sorted_lt _
  have jMem : j ∈ l.take m ++ l.drop m := by
    rw [List.take_append_drop]
    exact (Finset.mem_sort (· ≤ ·)).mpr hj
  have jDrop : j ∈ l.drop m := (List.mem_append.mp jMem).resolve_left
    (fun h => hdrop (List.mem_toFinset.mpr h))
  exact (List.pairwise_append.mp hsort).2.2 i (List.mem_toFinset.mp hkeep) j jDrop

/-- Membership is exactly strict-above or within the earliest cutoff ties. -/
theorem cutoff_membership_iff (eligible : Finset ℕ) (score : ℕ → S) (cutoff : S) (k i : ℕ) :
    i ∈ cutoffTop eligible score cutoff k ↔
      i ∈ eligible ∧ (cutoff < score i ∨
        (score i = cutoff ∧ i ∈ ordinalPrefix (tied eligible score cutoff) (k - (above eligible score cutoff).card))) := by
  constructor
  · intro h
    rcases Finset.mem_union.mp h with high | early
    · obtain ⟨inside, higher⟩ := Finset.mem_filter.mp high
      exact ⟨inside, Or.inl higher⟩
    · have tiedInside := Finset.mem_filter.mp (ordinal_prefix_subset _ _ early)
      exact ⟨tiedInside.1, Or.inr ⟨tiedInside.2, early⟩⟩
  · rintro ⟨inside, high | ⟨_, early⟩⟩
    · exact Finset.mem_union_left _ (Finset.mem_filter.mpr ⟨inside, high⟩)
    · exact Finset.mem_union_right _ early

private theorem cutoff_subset (eligible : Finset ℕ) (score : ℕ → S) (cutoff : S) (k : ℕ) :
    cutoffTop eligible score cutoff k ⊆ eligible := by
  intro i hi
  exact ((cutoff_membership_iff eligible score cutoff k i).mp hi).1

/-- A valid cutoff's counts ensure exactly `k` selected input ordinals. -/
theorem cutoff_card (eligible : Finset ℕ) (score : ℕ → S) (cutoff : S) (k : ℕ)
    (enough : (above eligible score cutoff).card ≤ k)
    (fillable : k ≤ (above eligible score cutoff).card + (tied eligible score cutoff).card) :
    (cutoffTop eligible score cutoff k).card = k := by
  let hi := above eligible score cutoff
  let ties := tied eligible score cutoff
  let used := ordinalPrefix ties (k - hi.card)
  have noOverlap : Disjoint hi used := by
    apply Finset.disjoint_left.mpr
    intro i inHigh inUsed
    have greater := (Finset.mem_filter.mp inHigh).2
    have equal := (Finset.mem_filter.mp (ordinal_prefix_subset _ _ inUsed)).2
    exact greater.ne equal.symm
  have fit : k - hi.card ≤ ties.card := by
    change k ≤ hi.card + ties.card at fillable
    omega
  have nodup : ((ties.sort (· ≤ ·)).take (k-hi.card)).Nodup :=
    (List.take_sublist _ _).nodup (Finset.sort_nodup _ _)
  have usedCard : used.card = k-hi.card := by
    change (((ties.sort (· ≤ ·)).take (k-hi.card)).toFinset).card = _
    rw [List.toFinset_card_of_nodup nodup, List.length_take, Finset.length_sort, min_eq_left fit]
  change (hi ∪ used).card = k
  rw [Finset.card_union_of_disjoint noOverlap, usedCard, Nat.add_sub_of_le enough]

/-- The cutoff selection strictly outranks every eligible excluded row in stable order. -/
theorem cutoff_precedes_outside (eligible : Finset ℕ) (score : ℕ → S) (cutoff : S) (k i j : ℕ)
    (iChosen : i ∈ cutoffTop eligible score cutoff k) (jEligible : j ∈ eligible)
    (jExcluded : j ∉ cutoffTop eligible score cutoff k) : before score i j := by
  have notHigh : ¬ cutoff < score j := fun greater => jExcluded
    ((cutoff_membership_iff eligible score cutoff k j).mpr ⟨jEligible, Or.inl greater⟩)
  have upper : score j ≤ cutoff := le_of_not_gt notHigh
  obtain ⟨_, high | ⟨equal, early⟩⟩ := (cutoff_membership_iff eligible score cutoff k i).mp iChosen
  · exact Or.inl (upper.trans_lt high)
  · rcases lt_or_eq_of_le upper with less | jEqual
    · exact Or.inl (by simpa only [← equal] using less)
    · have inTied : j ∈ tied eligible score cutoff := Finset.mem_filter.mpr ⟨jEligible, jEqual⟩
      have notEarly : j ∉ ordinalPrefix (tied eligible score cutoff) (k - (above eligible score cutoff).card) :=
        fun here => jExcluded (Finset.mem_union_right _ here)
      exact Or.inr ⟨equal.trans jEqual.symm, ordinal_prefix_precedes_remaining _ _ i j early inTied notEarly⟩

def exactTop (eligible selected : Finset ℕ) (score : ℕ → S) : Prop :=
  selected ⊆ eligible ∧ ∀ i ∈ selected, ∀ j ∈ eligible, j ∉ selected → before score i j

/-- Exact selections of the same cardinality agree in the tie-broken order. -/
theorem stable_exact_selection_unique (eligible left right : Finset ℕ) (score : ℕ → S)
    (sizes : left.card = right.card) (leftTop : exactTop eligible left score)
    (rightTop : exactTop eligible right score) : left = right := by
  apply Finset.eq_of_subset_of_card_le _ sizes.ge
  intro i hi
  by_contra missing
  have notSubset : ¬ right ⊆ left := fun h =>
    missing ((Finset.eq_of_subset_of_card_le h sizes.le).symm ▸ hi)
  obtain ⟨j, hj, notLeft⟩ := Finset.not_subset.mp notSubset
  exact before_irrefl score i (before_trans score
    (leftTop.2 i hi j (rightTop.1 hj) notLeft) (rightTop.2 j hj i (leftTop.1 hi) missing))

/-- The cutoff construction is the unique stable exact set of the given size. -/
theorem cutoff_eq_exact_top (eligible selected : Finset ℕ) (score : ℕ → S) (cutoff : S) (k : ℕ)
    (enough : (above eligible score cutoff).card ≤ k)
    (fillable : k ≤ (above eligible score cutoff).card + (tied eligible score cutoff).card)
    (referenceSize : selected.card = k) (referenceTop : exactTop eligible selected score) :
    cutoffTop eligible score cutoff k = selected := by
  exact stable_exact_selection_unique eligible _ selected score
    ((cutoff_card eligible score cutoff k enough fillable).trans referenceSize.symm)
    ⟨cutoff_subset _ _ _ _, fun i hi j hj hnot => cutoff_precedes_outside _ _ _ _ i j hi hj hnot⟩ referenceTop

/-- Sorting the selected rows alone yields the stable full-sort prefix. -/
theorem sorted_cutoff_eq_full_prefix (eligible : Finset ℕ) (score : ℕ → S) (cutoff : S) (k : ℕ)
    (enough : (above eligible score cutoff).card ≤ k)
    (fillable : k ≤ (above eligible score cutoff).card + (tied eligible score cutoff).card) :
    stableSort (cutoffTop eligible score cutoff k) score = (stableSort eligible score).take k := by
  let picked := cutoffTop eligible score cutoff k
  let first := stableSort picked score
  let suffix := stableSort (eligible \ picked) score
  have inside : picked ⊆ eligible := cutoff_subset _ _ _ _
  have memFirst (i : ℕ) : i ∈ first ↔ i ∈ picked := Finset.mem_sort _
  have memSuffix (i : ℕ) : i ∈ suffix ↔ i ∈ eligible ∧ i ∉ picked :=
    (Finset.mem_sort _).trans Finset.mem_sdiff
  have order : (first ++ suffix).Sorted (beforeOrEqual score) := by
    apply List.pairwise_append.mpr
    refine ⟨Finset.sort_sorted _ _, Finset.sort_sorted _ _, ?_⟩
    intro i hi j hj
    obtain ⟨available, outside⟩ := (memSuffix j).mp hj
    exact Or.inr (cutoff_precedes_outside _ _ _ _ i j ((memFirst i).mp hi) available outside)
  have nodup : (first ++ suffix).Nodup := by
    apply List.nodup_append.mpr
    refine ⟨Finset.sort_nodup _ _, Finset.sort_nodup _ _, ?_⟩
    intro i hi j hj same
    exact ((memSuffix j).mp hj).2 (same ▸ (memFirst i).mp hi)
  have perm : (first ++ suffix).Perm (stableSort eligible score) := by
    apply (List.perm_ext_iff_of_nodup nodup (Finset.sort_nodup _ _)).mpr
    intro i
    rw [List.mem_append, memFirst, memSuffix]
    rw [Finset.mem_sort]
    constructor
    · rintro (hi | ⟨hi, _⟩)
      · exact inside hi
      · exact hi
    · intro hi
      by_cases selected : i ∈ picked
      · exact Or.inl selected
      · exact Or.inr ⟨hi, selected⟩
  have combined : first ++ suffix = stableSort eligible score :=
    List.eq_of_perm_of_sorted perm order (Finset.sort_sorted _ _)
  have count : first.length = k := by
    change (picked.sort (beforeOrEqual score)).length = k
    rw [Finset.length_sort]
    exact cutoff_card _ _ _ _ enough fillable
  change first = (stableSort eligible score).take k
  rw [← combined, ← count, List.take_left]

end KAM.StableCutoffSelection

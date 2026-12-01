import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Filter
import Mathlib.Data.List.Basic

/-! The exact payload capacity of an original-row as-of shortlist. -/

namespace KAM.TemporalPayloadRuns

/-- A cutoff is represented by the number of original records eligible at that time. -/
def latest (kept : Finset ℕ) : ℕ → Option ℕ
  | 0 => none
  | count + 1 => if count ∈ kept then some count else latest kept count

theorem latest_eq_some_iff {kept : Finset ℕ} {count index : ℕ} :
    latest kept count = some index ↔
      index ∈ kept ∧ index < count ∧ ∀ other ∈ kept, other < count → other ≤ index := by
  induction count with
  | zero => simp [latest]
  | succ previous ih =>
    by_cases present : previous ∈ kept
    · rw [latest, if_pos present]
      constructor
      · intro same
        obtain rfl := Option.some.inj same
        exact ⟨present, Nat.lt_succ_self _, fun _ _ h => Nat.le_of_lt_succ h⟩
      · rintro ⟨_, upper, maximal⟩
        exact congrArg some (le_antisymm (maximal previous present (Nat.lt_succ_self _))
          (Nat.le_of_lt_succ upper))
    · rw [latest, if_neg present, ih]
      constructor
      · rintro ⟨h, bound, maximal⟩
        refine ⟨h, Nat.lt_succ_of_lt bound, ?_⟩
        intro other mem eligible
        exact maximal other mem (lt_of_le_of_ne (Nat.le_of_lt_succ eligible)
          (fun same => present (same ▸ mem)))
      · rintro ⟨h, bound, maximal⟩
        refine ⟨h, lt_of_le_of_ne (Nat.le_of_lt_succ bound)
          (fun same => present (same ▸ h)), ?_⟩
        exact fun other mem eligible => maximal other mem (Nat.lt_succ_of_lt eligible)

theorem latest_eq_none_iff {kept : Finset ℕ} {count : ℕ} :
    latest kept count = none ↔ ∀ index ∈ kept, count ≤ index := by
  induction count with
  | zero => simp [latest]
  | succ previous ih =>
    by_cases present : previous ∈ kept
    · rw [latest, if_pos present]
      constructor
      · intro impossible
        cases impossible
      · intro noneEligible
        exact False.elim (Nat.not_succ_le_self previous (noneEligible previous present))
    · rw [latest, if_neg present, ih]
      constructor
      · intro after index mem
        exact Nat.succ_le_of_lt (lt_of_le_of_ne (after index mem)
          (fun same => present (same.symm ▸ mem)))
      · exact fun after index mem => Nat.le_of_succ_le (after index mem)

def asOf {Value : Type*} (history : List Value) (kept : Finset ℕ)
    (count : ℕ) : Option Value :=
  (latest kept count).bind (fun index => history[index]?)

theorem asOf_zero {Value : Type*} (history : List Value) (kept : Finset ℕ) :
    asOf history kept 0 = none := rfl

theorem asOf_succ {Value : Type*} (history : List Value) (kept : Finset ℕ) (index : ℕ) :
    asOf history kept (index + 1) =
      if index ∈ kept then history[index]? else asOf history kept index := by
  by_cases present : index ∈ kept <;> simp [asOf, latest, present]

theorem asOf_eq_none_iff_no_eligible {Value : Type*} {history : List Value} {kept : Finset ℕ}
    (original : kept ⊆ Finset.range history.length) {count : ℕ} :
    asOf history kept count = none ↔ ∀ index ∈ kept, count ≤ index := by
  unfold asOf
  cases picked : latest kept count with
  | none =>
    exact ⟨fun _ => latest_eq_none_iff.mp picked, fun _ => rfl⟩
  | some index =>
    have legal := latest_eq_some_iff.mp picked
    have inside := Finset.mem_range.mp (original legal.1)
    constructor
    · intro absent
      change history[index]? = none at absent
      exact False.elim (Nat.not_le_of_gt inside (List.getElem?_eq_none_iff.mp absent))
    · intro absent
      exact False.elim (Nat.not_le_of_gt legal.2.1 (absent index legal.1))

theorem empty_history_has_no_answer {Value : Type*} {kept : Finset ℕ}
    (original : kept ⊆ Finset.range ([] : List Value).length) (cutoff : ℕ) :
    asOf ([] : List Value) kept cutoff = none := by
  apply (asOf_eq_none_iff_no_eligible original).2
  intro index member
  exact False.elim (Nat.not_lt_zero index (Finset.mem_range.mp (original member)))

def preserves {Value : Type*} (history : List Value) (kept : Finset ℕ) : Prop :=
  ∀ index < history.length, asOf history kept (index + 1) = history[index]?

section

variable {Value : Type*} [DecidableEq Value]

def starts (history : List Value) : Finset ℕ :=
  (Finset.range history.length).filter (fun i => i = 0 ∨ history[i - 1]? ≠ history[i]?)

theorem mem_starts {history : List Value} {i : ℕ} :
    i ∈ starts history ↔ i < history.length ∧ (i = 0 ∨ history[i - 1]? ≠ history[i]?) := by
  simp [starts]

theorem starts_subset_original (history : List Value) :
    starts history ⊆ Finset.range history.length :=
  fun _ member => Finset.mem_range.mpr (mem_starts.mp member).1

theorem empty_starts : starts ([] : List Value) = ∅ := by
  simp [starts]

/-- Adjacent recorded cutoffs cannot change their answer without retaining the record between them. -/
theorem contains_starts_of_preserves {history : List Value} {kept : Finset ℕ}
    (exactRead : preserves history kept) : starts history ⊆ kept := by
  intro index member
  obtain ⟨bound, _ | changePayload⟩ := mem_starts.mp member
  · subst index
    by_contra missing
    have answer := exactRead 0 bound
    rw [asOf_succ, if_neg missing, asOf_zero] at answer
    exact Nat.not_le_of_gt bound (List.getElem?_eq_none_iff.mp answer.symm)
  · by_contra missing
    cases index with
    | zero => exact changePayload rfl
    | succ i =>
      have earlier := exactRead i (Nat.lt_of_succ_lt bound)
      have newer := exactRead (i + 1) bound
      rw [asOf_succ, if_neg missing] at newer
      exact changePayload (earlier.symm.trans newer)

/-- Every original-row superset of the starts is safe, even with redundant same-value rows. -/
theorem preserves_of_contains_starts {history : List Value} {kept : Finset ℕ}
    (contains : starts history ⊆ kept) : preserves history kept := by
  intro index
  induction index with
  | zero =>
    intro bound
    have present := contains (mem_starts.mpr ⟨bound, Or.inl rfl⟩)
    rw [asOf_succ, if_pos present]
  | succ previous ih =>
    intro bound
    rw [asOf_succ]
    by_cases present : previous + 1 ∈ kept
    · rw [if_pos present]
    · rw [if_neg present, ih (Nat.lt_of_succ_lt bound)]
      by_contra distinct
      exact present (contains (mem_starts.mpr ⟨bound, Or.inr distinct⟩))

theorem preserves_iff_contains_starts {history : List Value} {kept : Finset ℕ} :
    preserves history kept ↔ starts history ⊆ kept :=
  ⟨contains_starts_of_preserves, preserves_of_contains_starts⟩

theorem full_cutoffs_iff_contains_starts {history : List Value} {kept : Finset ℕ} :
    (∀ cutoff ≤ history.length, asOf history kept cutoff =
      asOf history (Finset.range history.length) cutoff) ↔ starts history ⊆ kept := by
  rw [← preserves_iff_contains_starts]
  constructor
  · intro same index idx
    exact (same (index + 1) (Nat.succ_le_of_lt idx)).trans
      (by rw [asOf_succ, if_pos (Finset.mem_range.mpr idx)])
  · intro same cutoff bound
    cases cutoff with
    | zero => rfl
    | succ index =>
      have idx := Nat.lt_of_succ_le bound
      rw [same index idx, asOf_succ, if_pos (Finset.mem_range.mpr idx)]

/-- Equality in the cardinality lower bound identifies the same retained indices. -/
theorem starts_is_unique_minimum {history : List Value} {kept : Finset ℕ}
    (exactRead : preserves history kept) :
    (starts history).card ≤ kept.card ∧
      (kept.card = (starts history).card ↔ kept = starts history) := by
  have contains := contains_starts_of_preserves exactRead
  exact ⟨Finset.card_le_card contains,
    fun same => (Finset.eq_of_subset_of_card_le contains (Nat.le_of_eq same)).symm,
    congrArg Finset.card⟩

theorem budget_feasible_iff (history : List Value) (k : ℕ) :
    (∃ kept, kept ⊆ Finset.range history.length ∧ preserves history kept ∧ kept.card ≤ k) ↔
      (starts history).card ≤ k := by
  constructor
  · rintro ⟨_, _, correct, budget⟩
    exact (starts_is_unique_minimum correct).1.trans budget
  · intro budget
    exact ⟨starts history, starts_subset_original history,
      preserves_of_contains_starts (fun _ member => member), budget⟩

theorem recurring_payload_starts {a b : Value} (different : a ≠ b) :
    starts [a, b, a] = {0, 1, 2} := by
  ext i
  rw [mem_starts]
  simp only [List.length_cons, List.length_nil, Finset.mem_insert, Finset.mem_singleton]
  by_cases inside : i < 3
  · have index : i = 0 ∨ i = 1 ∨ i = 2 := by omega
    rcases index with rfl | rfl | rfl
    · simp
    · simp [different]
    · simp [Ne.symm different]
  · have outside : i ≠ 0 ∧ i ≠ 1 ∧ i ≠ 2 := by omega
    simp [inside, outside.1, outside.2.1, outside.2.2]

theorem recurring_payload_requires_three {a b : Value} (different : a ≠ b)
    {kept : Finset ℕ} (exactRead : preserves [a, b, a] kept) :
    3 ≤ kept.card := by
  have bound := (starts_is_unique_minimum exactRead).1
  rw [recurring_payload_starts different] at bound
  have size : ({0, 1, 2} : Finset ℕ).card = 3 := by decide
  simpa only [size] using bound

end

end KAM.TemporalPayloadRuns

import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Filter
import Mathlib.Data.Finset.Max
import Mathlib.Data.Int.Order.Basic
import Mathlib.Data.Finset.Dedup

/-! Minimum original-row retention across issue prefixes and knowledge cutoffs. -/

namespace KAM.BitemporalPayloadCapacity

structure Record (Value : Type*) where
  arrived : ℤ
  value : Value

variable {Value : Type*}

/-- There is an eligible payload only when the indexed row exists and has arrived. -/
def observed (history : List (Record Value)) (index : ℕ) (known : ℤ) : Option Value :=
  history[index]?.bind (fun row => if row.arrived ≤ known then some row.value else none)

theorem observed_eq_some_iff {history : List (Record Value)} {index : ℕ}
    {known : ℤ} {payload : Value} :
    observed history index known = some payload ↔
      ∃ row, history[index]? = some row ∧ row.arrived ≤ known ∧ row.value = payload := by
  unfold observed
  cases rowAt : history[index]? with
  | none => simp
  | some row =>
    by_cases visible : row.arrived ≤ known <;> simp [visible]

/-- Read the latest retained row below the issue-prefix count that is also known at the cutoff. -/
def read (history : List (Record Value)) (kept : Finset ℕ) (known : ℤ) : ℕ → Option Value
  | 0 => none
  | count + 1 =>
      if count ∈ kept then (observed history count known).orElse (fun _ => read history kept known count)
      else read history kept known count

theorem read_eq_of_latest {history : List (Record Value)} {kept : Finset ℕ}
    {known : ℤ} {count index : ℕ} {payload : Value}
    (inPrefix : index < count) (retained : index ∈ kept)
    (eligible : observed history index known = some payload)
    (noLater : ∀ i ∈ kept, index < i → i < count → observed history i known = none) :
    read history kept known count = some payload := by
  induction count with
  | zero => exact False.elim (Nat.not_lt_zero index inPrefix)
  | succ previous ih =>
    rcases lt_or_eq_of_le (Nat.le_of_lt_succ inPrefix) with earlier | same
    · have smaller := ih earlier (fun i mem later less =>
        noLater i mem later (Nat.lt_succ_of_lt less))
      by_cases last : previous ∈ kept
      · simp [read, last, noLater previous last earlier (Nat.lt_succ_self _), smaller]
      · simp [read, last, smaller]
    · subst index
      simp [read, retained, eligible]

theorem read_eq_none_iff {history : List (Record Value)} {kept : Finset ℕ}
    {known : ℤ} {count : ℕ} :
    read history kept known count = none ↔
      ∀ i ∈ kept, i < count → observed history i known = none := by
  induction count with
  | zero => simp [read]
  | succ previous ih =>
    have join : (∀ i ∈ kept, i < previous + 1 → observed history i known = none) ↔
        (previous ∈ kept → observed history previous known = none) ∧
        (∀ i ∈ kept, i < previous → observed history i known = none) := by
      constructor
      · intro absent
        exact ⟨fun mem => absent previous mem (Nat.lt_succ_self _),
          fun i mem less => absent i mem (Nat.lt_succ_of_lt less)⟩
      · rintro ⟨last, earlier⟩ i mem less
        rcases lt_or_eq_of_le (Nat.le_of_lt_succ less) with before | same
        · exact earlier i mem before
        · subst i
          exact last mem
    rw [join]
    by_cases last : previous ∈ kept
    · cases visible : observed history previous known <;> simp [read, last, visible, ih]
    · simp [read, last, ih]

def full (history : List (Record Value)) (known : ℤ) (count : ℕ) : Option Value :=
  read history (Finset.range history.length) known count

theorem full_succ {history : List (Record Value)} {known : ℤ} {index : ℕ}
    (legal : index < history.length) :
    full history known (index + 1) =
      (observed history index known).orElse (fun _ => full history known index) := by
  simp [full, read, Finset.mem_range.mpr legal]

/-- A row is necessary if it changes the complete previous-prefix answer at any cutoff where known. -/
def changes (history : List (Record Value)) (index : ℕ) : Prop :=
  ∃ row known, history[index]? = some row ∧ row.arrived ≤ known ∧
    full history known index ≠ some row.value

noncomputable def required (history : List (Record Value)) : Finset ℕ := by
  classical
  exact (Finset.range history.length).filter (changes history)

theorem mem_required {history : List (Record Value)} {index : ℕ} :
    index ∈ required history ↔ index < history.length ∧ changes history index := by
  classical
  simp [required]

theorem required_subset_original (history : List (Record Value)) :
    required history ⊆ Finset.range history.length :=
  fun _ mem => Finset.mem_range.mpr (mem_required.mp mem).1

theorem required_empty : required ([] : List (Record Value)) = ∅ := by
  classical
  simp [required]

theorem required_iff_full_differs {history : List (Record Value)} {index : ℕ}
    (legal : index < history.length) :
    index ∈ required history ↔
      ∃ known, full history known (index + 1) ≠ full history known index := by
  constructor
  · intro mem
    obtain ⟨row, known, picked, earlier, differs⟩ := (mem_required.mp mem).2
    have seen : observed history index known = some row.value :=
      observed_eq_some_iff.mpr ⟨row, picked, earlier, rfl⟩
    refine ⟨known, ?_⟩
    rw [full_succ legal, seen]
    exact Ne.symm differs
  · rintro ⟨known, differs⟩
    rw [full_succ legal] at differs
    cases seen : observed history index known with
    | none => exact False.elim (differs (by rw [seen]; rfl))
    | some value =>
      obtain ⟨row, picked, earlier, rfl⟩ := observed_eq_some_iff.mp seen
      refine mem_required.mpr ⟨legal, row, known, picked, earlier, ?_⟩
      rw [seen] at differs
      exact Ne.symm differs

def preserves (history : List (Record Value)) (kept : Finset ℕ) : Prop :=
  ∀ count ≤ history.length, ∀ known, read history kept known count = full history known count

theorem required_subset_of_preserves {history : List (Record Value)} {kept : Finset ℕ}
    (correct : preserves history kept) : required history ⊆ kept := by
  intro index mem
  by_contra dropped
  have legal := (mem_required.mp mem).1
  obtain ⟨known, differs⟩ := (required_iff_full_differs legal).mp mem
  have earlier := correct index legal.le known
  have later := correct (index + 1) legal known
  rw [read, if_neg dropped, earlier] at later
  exact differs later.symm

theorem preserves_of_contains_required {history : List (Record Value)} {kept : Finset ℕ}
    (contains : required history ⊆ kept) : preserves history kept := by
  intro count
  induction count with
  | zero =>
    intro _ _
    rfl
  | succ index ih =>
    intro legal known
    have inside : index < history.length := legal
    have smaller := ih inside.le known
    by_cases retained : index ∈ kept
    · rw [read, if_pos retained, full_succ inside, smaller]
    · rw [read, if_neg retained, smaller]
      by_contra differs
      exact retained (contains ((required_iff_full_differs inside).mpr ⟨known, Ne.symm differs⟩))

theorem preserves_iff_contains_required {history : List (Record Value)} {kept : Finset ℕ} :
    preserves history kept ↔ required history ⊆ kept :=
  ⟨required_subset_of_preserves, preserves_of_contains_required⟩

theorem required_is_unique_minimum {history : List (Record Value)} {kept : Finset ℕ}
    (correct : preserves history kept) :
    (required history).card ≤ kept.card ∧
      (kept.card = (required history).card ↔ kept = required history) := by
  have inclusion := required_subset_of_preserves correct
  exact ⟨Finset.card_le_card inclusion,
    fun same => (Finset.eq_of_subset_of_card_le inclusion (Nat.le_of_eq same)).symm,
    congrArg Finset.card⟩

theorem budget_feasible_iff (history : List (Record Value)) (capacity : ℕ) :
    (∃ kept, kept ⊆ Finset.range history.length ∧ preserves history kept ∧ kept.card ≤ capacity) ↔
      (required history).card ≤ capacity := by
  constructor
  · rintro ⟨_, _, correct, fits⟩
    exact (required_is_unique_minimum correct).1.trans fits
  · intro fits
    exact ⟨required history, required_subset_original history,
      preserves_of_contains_required (fun _ mem => mem), fits⟩

theorem first_row_required {history : List (Record Value)} {first : Record Value}
    (source : history[0]? = some first) : 0 ∈ required history := by
  have legal := (List.getElem?_eq_some_iff.mp source).1
  exact mem_required.mpr ⟨legal, first, first.arrived, source, le_rfl, by simp [full, read]⟩

def monotoneArrival (history : List (Record Value)) : Prop :=
  ∀ ⦃i j : ℕ⦄ ⦃old new : Record Value⦄,
    i ≤ j → history[i]? = some old → history[j]? = some new → old.arrived ≤ new.arrived

/-- Under nondecreasing arrival order, an arrived next row always knows its immediate predecessor. -/
theorem monotone_successor_iff_change {history : List (Record Value)} {index : ℕ}
    {older newer : Record Value} (monotone : monotoneArrival history)
    (previous : history[index]? = some older) (next : history[index + 1]? = some newer) :
    index + 1 ∈ required history ↔ older.value ≠ newer.value := by
  have inside := (List.getElem?_eq_some_iff.mp next).1
  have clocks : older.arrived ≤ newer.arrived := monotone (Nat.le_succ index) previous next
  have previousKnown (known : ℤ) (arrived : newer.arrived ≤ known) :
      full history known (index + 1) = some older.value := by
    rw [full_succ (Nat.lt_of_succ_lt inside)]
    simp [observed, previous, clocks.trans arrived]
  constructor
  · intro mem
    obtain ⟨candidate, known, picked, arrived, differs⟩ := (mem_required.mp mem).2
    have same := Option.some.inj (picked.symm.trans next)
    subst candidate
    rw [previousKnown known arrived] at differs
    exact fun equal => differs (congrArg some equal)
  · intro different
    refine mem_required.mpr ⟨inside, newer, newer.arrived, next, le_rfl, ?_⟩
    rw [previousKnown newer.arrived le_rfl]
    exact fun same => different (Option.some.inj same)

theorem monotone_required_iff_first_or_adjacent_change {history : List (Record Value)} {index : ℕ}
    (monotone : monotoneArrival history) :
    index ∈ required history ↔ index < history.length ∧
      (index = 0 ∨ history[index - 1]?.map Record.value ≠ history[index]?.map Record.value) := by
  by_cases legal : index < history.length
  · cases index with
    | zero =>
      have first := first_row_required (history := history)
        (show history[0]? = some history[0] from by simp [legal])
      simp [first, legal]
    | succ i =>
      have old : i < history.length := Nat.lt_of_succ_lt legal
      have previous : history[i]? = some history[i] := by simp [old]
      have next : history[i + 1]? = some history[i + 1] := by simp [legal]
      rw [monotone_successor_iff_change monotone previous next]
      simp [legal, old]
  · have noMember : index ∉ required history := fun mem => legal (mem_required.mp mem).1
    simp [legal, noMember]

theorem reversed_equal_payload_requires_both {earlyArrival lateArrival : ℤ} (value : Value)
    (reversed : lateArrival < earlyArrival) :
    required [⟨earlyArrival, value⟩, ⟨lateArrival, value⟩] = {0, 1} := by
  let source : List (Record Value) := [⟨earlyArrival, value⟩, ⟨lateArrival, value⟩]
  change required source = {0, 1}
  have mustFirst : 0 ∈ required source :=
    first_row_required (history := source) (first := ⟨earlyArrival, value⟩) rfl
  have secondIn : 1 < source.length := by
    change (1 : ℕ) < 2
    decide
  have mustSecond : 1 ∈ required source := by
    refine mem_required.mpr ⟨secondIn, ⟨lateArrival, value⟩, lateArrival, rfl, le_rfl, ?_⟩
    have prior : observed source 0 lateArrival = none := by
      simp [source, observed, not_le_of_gt reversed]
    rw [show (1 : ℕ) = 0 + 1 from rfl, full_succ (Nat.zero_lt_one.trans secondIn), prior]
    simp [full, read]
  ext i
  constructor
  · intro included
    have localBound : i < 2 := (mem_required.mp included).1
    have choices : i = 0 ∨ i = 1 := by omega
    simpa using choices
  · intro choice
    rcases (show i = 0 ∨ i = 1 from by simpa using choice) with rfl | rfl
    · exact mustFirst
    · exact mustSecond

/-- All and only the clocks at which an arrival flag can change. -/
def arrivalTimes (history : List (Record Value)) : Finset ℤ :=
  (history.map Record.arrived).toFinset

theorem arrival_mem_of_index {history : List (Record Value)} {index : ℕ} {row : Record Value}
    (atIndex : history[index]? = some row) : row.arrived ∈ arrivalTimes history := by
  obtain ⟨inside, identity⟩ := List.getElem?_eq_some_iff.mp atIndex
  rw [arrivalTimes, List.mem_toFinset, List.mem_map]
  exact ⟨row, identity ▸ List.getElem_mem inside, rfl⟩

theorem observed_eq_of_agreeing_arrivals {history : List (Record Value)} {known query : ℤ}
    (agree : ∀ t ∈ arrivalTimes history, t ≤ known ↔ t ≤ query) (index : ℕ) :
    observed history index known = observed history index query := by
  unfold observed
  cases source : history[index]? with
  | none => rfl
  | some row =>
    have flags := agree row.arrived (arrival_mem_of_index source)
    by_cases visible : row.arrived ≤ known
    · simp [visible, flags.mp visible]
    · have other : ¬ row.arrived ≤ query := fun seen => visible (flags.mpr seen)
      simp [visible, other]

theorem read_eq_of_agreeing_arrivals {history : List (Record Value)} {known query : ℤ}
    (agree : ∀ t ∈ arrivalTimes history, t ≤ known ↔ t ≤ query)
    (kept : Finset ℕ) (count : ℕ) :
    read history kept known count = read history kept query count := by
  induction count with
  | zero => rfl
  | succ index earlier =>
    rw [read, read, observed_eq_of_agreeing_arrivals agree index, earlier]

/-- A witness can be checked at an actual arrival time in the finite history. -/
theorem required_iff_at_critical_arrival {history : List (Record Value)} {index : ℕ}
    (inside : index < history.length) :
    index ∈ required history ↔
      ∃ row known, history[index]? = some row ∧ known ∈ arrivalTimes history ∧
        row.arrived ≤ known ∧ full history known index ≠ some row.value := by
  constructor
  · intro included
    obtain ⟨row, known, source, arrived, differs⟩ := (mem_required.mp included).2
    let eligible := (arrivalTimes history).filter (fun t => t ≤ known)
    have existsEligible : eligible.Nonempty :=
      ⟨row.arrived, Finset.mem_filter.mpr ⟨arrival_mem_of_index source, arrived⟩⟩
    let critical := eligible.max' existsEligible
    have member := Finset.mem_filter.mp (eligible.max'_mem existsEligible)
    have agree (t : ℤ) (seen : t ∈ arrivalTimes history) : t ≤ known ↔ t ≤ critical :=
      ⟨fun older => Finset.le_max' eligible t (Finset.mem_filter.mpr ⟨seen, older⟩),
        fun older => older.trans member.2⟩
    refine ⟨row, critical, source, member.1,
      (agree row.arrived (arrival_mem_of_index source)).mp arrived, ?_⟩
    have same : full history known index = full history critical index :=
      read_eq_of_agreeing_arrivals agree (Finset.range history.length) index
    rwa [← same]
  · rintro ⟨row, known, source, _, arrived, differs⟩
    exact mem_required.mpr ⟨inside, row, known, source, arrived, differs⟩

end KAM.BitemporalPayloadCapacity

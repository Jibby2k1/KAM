import Mathlib.Data.Finset.Filter
import Mathlib.Data.Finset.Card
import Mathlib.Algebra.Order.BigOperators.Group.Finset

/-!
### A sharp per-pair limit from observable-input collisions

An intact context accepts exact answers and its incomplete counterpart accepts
an abstention. The accepted output sets are disjoint for each pair. A
deterministic decoder can use any function of the observed representation.
-/

namespace KAM.EvidenceCollision

open scoped BigOperators

variable {Input Output Case : Type*}

def pairCorrect (decode : Input → Output) (intact incomplete : Case → Input)
    (answer abstain : Case → Set Output) (i : Case) : Prop :=
  decode (intact i) ∈ answer i ∧ decode (incomplete i) ∈ abstain i

theorem collision_rules_out_pair_success (decode : Input → Output) (intact incomplete : Case → Input)
    (answer abstain : Case → Set Output) (i : Case)
    (labels : Disjoint (answer i) (abstain i)) (collision : intact i = incomplete i) :
    ¬ pairCorrect decode intact incomplete answer abstain i := by
  rintro ⟨present, missing⟩
  rw [← collision] at missing
  exact Set.disjoint_left.mp labels present missing

theorem success_requires_distinct_inputs (decode : Input → Output) (intact incomplete : Case → Input)
    (answer abstain : Case → Set Output) (i : Case)
    (labels : Disjoint (answer i) (abstain i))
    (success : pairCorrect decode intact incomplete answer abstain i) :
    intact i ≠ incomplete i :=
  fun collision => collision_rules_out_pair_success decode intact incomplete answer abstain i labels collision success

/-- A single distinct pair admits a deterministic decoder with both requested outputs. -/
theorem single_pair_ceiling_is_sharp (intact incomplete : Case → Input)
    (answer abstain : Case → Set Output) (i : Case)
    (labels : Disjoint (answer i) (abstain i))
    (possibleAnswer : (answer i).Nonempty) (possibleAbstain : (abstain i).Nonempty) :
    (∃ decode, pairCorrect decode intact incomplete answer abstain i) ↔ intact i ≠ incomplete i := by
  classical
  constructor
  · rintro ⟨decode, success⟩
    exact success_requires_distinct_inputs decode intact incomplete answer abstain i labels success
  · intro different
    obtain ⟨a, ha⟩ := possibleAnswer
    obtain ⟨b, hb⟩ := possibleAbstain
    refine ⟨fun x => if x = intact i then a else b, ?_⟩
    exact ⟨by simpa using ha, by simpa [Ne.symm different] using hb⟩

/-- Count every whole-panel collision against the attainable paired correctness. -/
theorem panel_pair_count_ceiling (panel : Finset Case) (decode : Input → Output)
    (intact incomplete : Case → Input) (answer abstain : Case → Set Output)
    [DecidablePred (pairCorrect decode intact incomplete answer abstain)]
    [DecidablePred (fun i => intact i ≠ incomplete i)]
    (labels : ∀ i ∈ panel, Disjoint (answer i) (abstain i)) :
    (panel.filter (pairCorrect decode intact incomplete answer abstain)).card ≤
      (panel.filter (fun i => intact i ≠ incomplete i)).card := by
  apply Finset.card_le_card
  intro i hi
  have h := Finset.mem_filter.mp hi
  exact Finset.mem_filter.mpr ⟨h.1, success_requires_distinct_inputs decode intact incomplete answer abstain i
    (labels i h.1) h.2⟩

/-- An observed collision cannot be resolved by another deterministic stage. -/
theorem collisions_persist_under_processing {State : Type*} (process : Input → State) (a b : Input)
    (same : a=b) : process a = process b := congrArg process same


/-- If distinct question pairs never share an observation, all non-colliding
pairs can be solved simultaneously by a deterministic oracle. -/
theorem panel_ceiling_is_sharp (panel : Finset Case) (intact incomplete : Case → Input)
    (answer abstain : Case → Set Output) (fallback : Output)
    (possibleAnswer : ∀ i ∈ panel, (answer i).Nonempty)
    (possibleAbstain : ∀ i ∈ panel, (abstain i).Nonempty)
    (labels : ∀ i ∈ panel, Disjoint (answer i) (abstain i))
    (uniqueOwner : ∀ i ∈ panel, ∀ j ∈ panel, ∀ x,
      (x = intact i ∨ x = incomplete i) → (x = intact j ∨ x = incomplete j) → i = j) :
    ∃ decode, ∀ i ∈ panel, pairCorrect decode intact incomplete answer abstain i ↔ intact i ≠ incomplete i := by
  classical
  let decode : Input → Output := fun x =>
    if h : ∃ i, i ∈ panel ∧ x = intact i then
      Classical.choose (possibleAnswer (Classical.choose h) (Classical.choose_spec h).1)
    else if h : ∃ i, i ∈ panel ∧ x = incomplete i then
      Classical.choose (possibleAbstain (Classical.choose h) (Classical.choose_spec h).1)
    else fallback
  refine ⟨decode, ?_⟩
  intro i hi
  refine ⟨success_requires_distinct_inputs decode intact incomplete answer abstain i (labels i hi), ?_⟩
  intro distinct
  have iA : ∃ j, j ∈ panel ∧ intact i = intact j := ⟨i,hi,rfl⟩
  have iB : ∃ j, j ∈ panel ∧ incomplete i = incomplete j := ⟨i,hi,rfl⟩
  have noA : ¬ ∃ j, j ∈ panel ∧ incomplete i = intact j := by
    rintro ⟨j,hj,same⟩
    have one := uniqueOwner i hi j hj (incomplete i) (Or.inr rfl) (Or.inl same)
    subst j
    exact distinct same.symm
  constructor
  · simp only [decode, dif_pos iA]
    let j := Classical.choose iA
    have witnessed := Classical.choose_spec iA
    have owner : j = i := uniqueOwner j witnessed.1 i hi (intact i) (Or.inl witnessed.2) (Or.inl rfl)
    let selected := Classical.choose (possibleAnswer j witnessed.1)
    have winner : selected ∈ answer j := Classical.choose_spec (possibleAnswer j witnessed.1)
    exact Eq.mp (congrArg (fun k => selected ∈ answer k) owner) winner
  · simp only [decode, dif_neg noA, dif_pos iB]
    let j := Classical.choose iB
    have witnessed := Classical.choose_spec iB
    have owner : j = i := uniqueOwner j witnessed.1 i hi (incomplete i) (Or.inr witnessed.2) (Or.inr rfl)
    let selected := Classical.choose (possibleAbstain j witnessed.1)
    have winner : selected ∈ abstain j := Classical.choose_spec (possibleAbstain j witnessed.1)
    exact Eq.mp (congrArg (fun k => selected ∈ abstain k) owner) winner

end KAM.EvidenceCollision

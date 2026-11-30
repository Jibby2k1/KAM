import Mathlib.Data.Finset.Card
import Mathlib.Data.Finset.Union
import Mathlib.Data.List.Forall2
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

/-!
### Exact finite evidence composition and a selective response rule

Each evidence layer is an observed finite relation. A chain must begin at a
specified candidate and follow one edge from each relation in order. The reader
propagates the full set of candidates, and emits a value only when precisely
one terminal value remains. Soundness concerns paths in the supplied relations.
When they are subsets of sound reference relations, the answer is constrained
by the reference paths. Edge extraction and alias normalization are premises.
-/

namespace KAM.EvidenceComposition

variable {Node : Type*} [DecidableEq Node]

abbrev Layer (Node : Type*) := Node → Finset Node

def propagate : List (Layer Node) → Finset Node → Finset Node
  | [], starts => starts
  | step :: later, starts => propagate later (starts.biUnion step)

def chain : List (Layer Node) → Node → Node → Prop
  | [], x, y => x = y
  | step :: later, x, y => ∃ z ∈ step x, chain later z y

/-- The frontier preserves exactly the endpoints with a witness at every step. -/
theorem mem_propagate_iff (layers : List (Layer Node)) (starts : Finset Node) (y : Node) :
    y ∈ propagate layers starts ↔ ∃ x ∈ starts, chain layers x y := by
  induction layers generalizing starts with
  | nil =>
      simp only [propagate, chain]
      constructor
      · intro member
        exact ⟨y, member, rfl⟩
      · rintro ⟨x, member, rfl⟩
        exact member
  | cons step later ih =>
      simp only [propagate, ih, Finset.mem_biUnion, chain]
      constructor
      · rintro ⟨z, ⟨x, member, edge⟩, rest⟩
        exact ⟨x, member, z, edge, rest⟩
      · rintro ⟨x, member, z, edge, rest⟩
        exact ⟨z, ⟨x, member, edge⟩, rest⟩

/-- Exact propagation can reuse the frontier computed for a prefix of layers. -/
theorem propagate_append (first second : List (Layer Node)) (starts : Finset Node) :
    propagate (first ++ second) starts = propagate second (propagate first starts) := by
  induction first generalizing starts with
  | nil => rfl
  | cons step later ih =>
      simpa only [List.cons_append, propagate] using ih (starts.biUnion step)

/-- Adding start nodes or edges cannot remove any reachable terminal. -/
theorem propagate_mono {small full : List (Layer Node)}
    (sublayers : List.Forall₂ (fun a b => ∀ x, a x ⊆ b x) small full)
    {seedSmall seedFull : Finset Node} (subseeds : seedSmall ⊆ seedFull) :
    propagate small seedSmall ⊆ propagate full seedFull := by
  induction sublayers generalizing seedSmall seedFull with
  | nil => exact subseeds
  | cons subedge _ ih =>
      apply ih
      intro y elsewhere
      obtain ⟨x, h, edge⟩ := Finset.mem_biUnion.mp elsewhere
      exact Finset.mem_biUnion.mpr ⟨x, subseeds h, subedge x edge⟩

noncomputable def resolve (ends : Finset Node) : Option Node :=
  if h : ends.card = 1 then some (Finset.card_eq_one.mp h).choose else none

omit [DecidableEq Node] in
/-- The output is exactly the one endpoint shared by all compatible paths. -/
theorem resolve_iff_singleton (ends : Finset Node) (answer : Node) :
    resolve ends = some answer ↔ ends = {answer} := by
  constructor
  · intro output
    unfold resolve at output
    split at output
    · rename_i unique
      have singleton := (Finset.card_eq_one.mp unique).choose_spec
      exact singleton.trans (congrArg (fun x => ({x} : Finset Node)) (Option.some.inj output))
    · contradiction
  · intro singleton
    subst ends
    have unique : ({answer} : Finset Node).card = 1 := Finset.card_singleton _
    unfold resolve
    rw [dif_pos unique]
    have chosen := (Finset.card_eq_one.mp unique).choose_spec
    exact congrArg some (Finset.singleton_inj.mp chosen.symm)

omit [DecidableEq Node] in
theorem resolve_none_iff_nonunique (ends : Finset Node) :
    resolve ends = none ↔ ends.card ≠ 1 := by
  by_cases one : ends.card = 1 <;> simp [resolve, one]

omit [DecidableEq Node] in
theorem distinct_endpoints_force_abstention (ends : Finset Node) {a b : Node}
    (ha : a ∈ ends) (hb : b ∈ ends) (distinct : a ≠ b) : resolve ends = none := by
  apply (resolve_none_iff_nonunique ends).mpr
  intro one
  obtain ⟨x, singleton⟩ := Finset.card_eq_one.mp one
  rw [singleton, Finset.mem_singleton] at ha hb
  exact distinct (ha.trans hb.symm)

/-- Every certified answer has a witnessed chain through the input layers. -/
theorem certified_answer_has_chain (layers : List (Layer Node)) (starts : Finset Node) (answer : Node)
    (certified : resolve (propagate layers starts) = some answer) :
    ∃ x ∈ starts, chain layers x answer := by
  apply (mem_propagate_iff layers starts answer).mp
  rw [(resolve_iff_singleton _ _).mp certified]
  exact Finset.mem_singleton_self _

/-- One witnessed endpoint plus uniqueness across all paths is enough for a certificate. -/
theorem certify_unique_path_endpoint (layers : List (Layer Node)) (starts : Finset Node)
    (answer : Node) (witness : ∃ x ∈ starts, chain layers x answer)
    (unique : ∀ x ∈ starts, ∀ y, chain layers x y → y = answer) :
    resolve (propagate layers starts) = some answer := by
  apply (resolve_iff_singleton _ _).mpr
  ext y
  rw [mem_propagate_iff, Finset.mem_singleton]
  constructor
  · rintro ⟨x, hx, h⟩
    exact unique x hx y h
  · rintro rfl
    exact witness

/-- If the references give a unique endpoint, any certified subgraph answer equals it. -/
theorem deletion_cannot_switch_certified_answer {small full : List (Layer Node)}
    (sublayers : List.Forall₂ (fun a b => ∀ x, a x ⊆ b x) small full)
    {seedSmall seedFull : Finset Node} (subseeds : seedSmall ⊆ seedFull) {a b : Node}
    (original : resolve (propagate full seedFull) = some a)
    (reduced : resolve (propagate small seedSmall) = some b) : b = a := by
  have witness : b ∈ propagate small seedSmall := by
    rw [(resolve_iff_singleton _ _).mp reduced]
    exact Finset.mem_singleton_self _
  have still := propagate_mono sublayers subseeds witness
  rwa [(resolve_iff_singleton _ _).mp original, Finset.mem_singleton] at still

/-- A certified answer survives deletions exactly when at least one complete path survives. -/
theorem deletion_preserves_answer_iff_path_survives {small full : List (Layer Node)}
    (sublayers : List.Forall₂ (fun a b => ∀ x, a x ⊆ b x) small full)
    {seedSmall seedFull : Finset Node} (subseeds : seedSmall ⊆ seedFull) {answer : Node}
    (original : resolve (propagate full seedFull) = some answer) :
    resolve (propagate small seedSmall) = some answer ↔ ∃ x ∈ seedSmall, chain small x answer := by
  constructor
  · exact certified_answer_has_chain small seedSmall answer
  · intro witness
    apply certify_unique_path_endpoint small seedSmall answer witness
    intro x hx y reaches
    have smallMem := (mem_propagate_iff small seedSmall y).mpr ⟨x, hx, reaches⟩
    have fullMem := propagate_mono sublayers subseeds smallMem
    rwa [(resolve_iff_singleton _ _).mp original, Finset.mem_singleton] at fullMem

/-- A locally ambiguous alias can be resolved by propagating both candidates through the next layer. -/
theorem local_ambiguity_can_have_unique_terminal :
    ∃ first second : Layer ℕ,
      resolve (propagate [first] {0}) = none ∧
      resolve (propagate [first, second] {0}) = some 3 ∧
      resolve (propagate [second] {1}) = none := by
  let first : Layer ℕ := fun x => if x = 0 then {1, 2} else ∅
  let second : Layer ℕ := fun x => if x = 2 then {3} else ∅
  refine ⟨first, second, ?_, ?_, ?_⟩
  · apply (resolve_none_iff_nonunique _).mpr
    change (propagate [first] {0}).card ≠ 1
    decide
  · apply (resolve_iff_singleton _ _).mpr
    decide
  · apply (resolve_none_iff_nonunique _).mpr
    decide

/-- The omitted route can move a binary endpoint posterior only within its remaining mass. -/
theorem binary_route_marginal_interval (kept endpoint other : ℝ)
    (mass : kept ≤ 1) (probability : 0 ≤ other ∧ other ≤ 1) :
    kept * endpoint ≤ kept * endpoint + (1 - kept) * other ∧
      kept * endpoint + (1 - kept) * other ≤ kept * endpoint + (1 - kept) := by
  have weight : 0 ≤ 1 - kept := sub_nonneg.mpr mass
  have lower := mul_nonneg weight probability.1
  have upper := mul_le_mul_of_nonneg_left probability.2 weight
  rw [mul_one] at upper
  exact ⟨by linarith, by linarith⟩

/-- A strict B decision is already determined exactly when the lower endpoint beats one half. -/
theorem binary_route_always_right_iff (kept endpoint : ℝ) (mass : kept ≤ 1) :
    (∀ other : ℝ, 0 ≤ other ∧ other ≤ 1 →
        1 / 2 < kept * endpoint + (1 - kept) * other) ↔ 1 / 2 < kept * endpoint := by
  constructor
  · intro every
    simpa using every 0 ⟨by norm_num, by norm_num⟩
  · intro lower other valid
    exact lt_of_lt_of_le lower (binary_route_marginal_interval kept endpoint other mass valid).1

/-- A strict A decision is already determined exactly when the upper endpoint is below one half. -/
theorem binary_route_always_left_iff (kept endpoint : ℝ) (mass : kept ≤ 1) :
    (∀ other : ℝ, 0 ≤ other ∧ other ≤ 1 →
        kept * endpoint + (1 - kept) * other < 1 / 2) ↔
      kept * endpoint + (1 - kept) < 1 / 2 := by
  constructor
  · intro every
    simpa using every 1 ⟨by norm_num, by norm_num⟩
  · intro upper other valid
    exact lt_of_le_of_lt (binary_route_marginal_interval kept endpoint other mass valid).2 upper

end KAM.EvidenceComposition

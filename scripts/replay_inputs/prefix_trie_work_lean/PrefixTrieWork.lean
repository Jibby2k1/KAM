import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Finset.Union
import Mathlib.Data.List.Infix
import Mathlib.Data.Real.Basic

/-! Exact logical work for evaluating deterministic causal prefix states. -/

namespace KAM.PrefixTrieWork

variable {Token : Type*} [DecidableEq Token]

def nonemptyPrefixes (prompt : List Token) : Finset (List Token) :=
  prompt.inits.toFinset.erase []

def needed (prompts : Finset (List Token)) : Finset (List Token) :=
  prompts.biUnion nonemptyPrefixes

theorem mem_nonemptyPrefixes {node prompt : List Token} :
    node ∈ nonemptyPrefixes prompt ↔ node ≠ [] ∧ node <+: prompt := by
  simp [nonemptyPrefixes, List.mem_inits]

theorem mem_needed {node : List Token} {prompts : Finset (List Token)} :
    node ∈ needed prompts ↔ node ≠ [] ∧ ∃ prompt ∈ prompts, node <+: prompt := by
  simp only [needed, Finset.mem_biUnion, mem_nonemptyPrefixes]
  constructor
  · rintro ⟨prompt, member, nonempty, prefixPart⟩
    exact ⟨nonempty, prompt, member, prefixPart⟩
  · rintro ⟨nonempty, prompt, member, prefixPart⟩
    exact ⟨prompt, member, nonempty, prefixPart⟩

theorem target_is_needed {prompt : List Token} {prompts : Finset (List Token)}
    (member : prompt ∈ prompts) (nonempty : prompt ≠ []) :
    prompt ∈ needed prompts :=
  mem_needed.mpr ⟨nonempty, prompt, member, List.prefix_refl _⟩

theorem needed_closed {node parent : List Token} {prompts : Finset (List Token)}
    (member : node ∈ needed prompts) (p : parent <+: node) (nonempty : parent ≠ []) :
    parent ∈ needed prompts := by
  obtain ⟨_, prompt, present, prefixPart⟩ := mem_needed.mp member
  exact mem_needed.mpr ⟨nonempty, prompt, present, p.trans prefixPart⟩

theorem needed_union (left right : Finset (List Token)) :
    needed (left ∪ right) = needed left ∪ needed right := by
  ext node
  simp only [mem_needed, Finset.mem_union]
  constructor
  · rintro ⟨nonempty, prompt, present, prefixPart⟩
    rcases present with present | present
    · exact Or.inl ⟨nonempty, prompt, present, prefixPart⟩
    · exact Or.inr ⟨nonempty, prompt, present, prefixPart⟩
  · rintro (⟨nonempty, prompt, present, prefixPart⟩ | ⟨nonempty, prompt, present, prefixPart⟩)
    · exact ⟨nonempty, prompt, Or.inl present, prefixPart⟩
    · exact ⟨nonempty, prompt, Or.inr present, prefixPart⟩

def covers (prompts evaluated : Finset (List Token)) : Prop :=
  (∀ prompt ∈ prompts, prompt ≠ [] → prompt ∈ evaluated) ∧
  (∀ node ∈ evaluated, ∀ parent : List Token, parent ≠ [] →
    parent <+: node → parent ∈ evaluated)

theorem needed_covers (prompts : Finset (List Token)) :
    covers prompts (needed prompts) :=
  ⟨fun _ member nonempty => target_is_needed member nonempty,
    fun _ member _ nonempty prefixPart => needed_closed member prefixPart nonempty⟩

theorem cover_contains_needed {prompts evaluated : Finset (List Token)}
    (cover : covers prompts evaluated) : needed prompts ⊆ evaluated := by
  intro node member
  obtain ⟨nonempty, prompt, present, prefixPart⟩ := mem_needed.mp member
  have promptNonempty : prompt ≠ [] := by
    rintro rfl
    exact nonempty (List.eq_nil_of_prefix_nil prefixPart)
  exact cover.2 _ (cover.1 _ present promptNonempty) _ nonempty prefixPart

def weightedWork (weight : List Token → ℝ) (nodes : Finset (List Token)) : ℝ :=
  ∑ node ∈ nodes, weight node

theorem minimal_weighted_work {prompts evaluated : Finset (List Token)}
    (cover : covers prompts evaluated) (weight : List Token → ℝ)
    (nonnegative : ∀ node, 0 ≤ weight node) :
    weightedWork weight (needed prompts) ≤ weightedWork weight evaluated :=
  Finset.sum_le_sum_of_subset_of_nonneg (cover_contains_needed cover)
    (fun node _ _ => nonnegative node)

theorem unique_pos_weight_minimum {prompts evaluated : Finset (List Token)}
    (cover : covers prompts evaluated) (weight : List Token → ℝ)
    (positive : ∀ node, 0 < weight node) :
    weightedWork weight evaluated = weightedWork weight (needed prompts) ↔
      evaluated = needed prompts := by
  constructor
  · intro eq
    by_contra different
    obtain ⟨extra, present, absent⟩ := Finset.exists_of_ssubset
      (ssubset_of_subset_of_ne (cover_contains_needed cover) (Ne.symm different))
    have greater : weightedWork weight (needed prompts) < weightedWork weight evaluated :=
      Finset.sum_lt_sum_of_subset (cover_contains_needed cover) present absent
        (positive extra) (fun node _ _ => (positive node).le)
    exact (ne_of_lt greater) eq.symm
  · rintro rfl
    rfl

theorem duplicate_group_work (weight : List Token → ℝ) (left right : Finset (List Token)) :
    weightedWork weight (needed left) + weightedWork weight (needed right) =
      weightedWork weight (needed (left ∪ right)) +
        weightedWork weight (needed left ∩ needed right) := by
  rw [needed_union]
  exact (Finset.sum_union_inter (f := weight) (s₁ := needed left) (s₂ := needed right)).symm

theorem proper_needed_parent_earlier {prompts : Finset (List Token)} {parent node : List Token}
    (member : node ∈ needed prompts) (nonequal : parent ≠ node)
    (nonempty : parent ≠ []) (parentPrefix : parent <+: node) :
    parent ∈ needed prompts ∧ parent.length < node.length := by
  refine ⟨needed_closed member parentPrefix nonempty, ?_⟩
  obtain ⟨tail, eq⟩ := parentPrefix
  have tailNonempty : tail ≠ [] := by
    rintro rfl
    exact nonequal (by simpa using eq)
  have tailLength : 0 < tail.length := List.length_pos_iff.mpr tailNonempty
  rw [← eq, List.length_append]
  omega

def causalWeight (pairWeight tokenWeight : ℝ) (node : List Token) : ℝ :=
  pairWeight * node.length + tokenWeight

omit [DecidableEq Token] in
theorem positive_causal_weight (pairWeight tokenWeight : ℝ)
    (pairNonnegative : 0 ≤ pairWeight) (tokenPositive : 0 < tokenWeight)
    (node : List Token) : 0 < causalWeight pairWeight tokenWeight node :=
  add_pos_of_nonneg_of_pos (mul_nonneg pairNonnegative (Nat.cast_nonneg _)) tokenPositive

def prefixState {State : Type*} (step : State → Token → State) (start : State)
    (tokens : List Token) : State :=
  tokens.foldl step start

omit [DecidableEq Token] in
theorem reuse_prefix_state {State : Type*} (step : State → Token → State) (start : State)
    (prefixPart suffix : List Token) :
    prefixState step start (prefixPart ++ suffix) =
      prefixState step (prefixState step start prefixPart) suffix := by
  simp [prefixState, List.foldl_append]

omit [DecidableEq Token] in
theorem reuse_across_splits {State : Type*} (step : State → Token → State) (start : State)
    {leftPrefix leftSuffix rightPrefix rightSuffix : List Token}
    (samePrompt : leftPrefix ++ leftSuffix = rightPrefix ++ rightSuffix) :
    prefixState step (prefixState step start leftPrefix) leftSuffix =
      prefixState step (prefixState step start rightPrefix) rightSuffix := by
  simpa only [reuse_prefix_state] using congrArg (prefixState step start) samePrompt

end KAM.PrefixTrieWork

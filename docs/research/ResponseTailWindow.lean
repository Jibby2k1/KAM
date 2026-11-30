import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Defs
import Mathlib.Data.Nat.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
### Causality and work of selective dense attention at the response boundary

An exact layer is causal when equal prefixes give equal output prefixes. A
hybrid layer chooses the sparse or dense implementation by query row, using a
fixed boundary. The theorem composes this rule through all model layers. Dot
pair counts include only the dense suffix, before any hardware overhead.
-/

namespace KAM.ResponseTailWindow

open scoped BigOperators

abbrev Sequence (State : Type*) := ℕ → State
abbrev Transform (State : Type*) := Sequence State → Sequence State

variable {State : Type*}

def agree (cutoff : ℕ) (a b : Sequence State) : Prop := ∀ i < cutoff, a i = b i

def causal (read : Transform State) : Prop :=
  ∀ cutoff a b, agree cutoff a b → agree cutoff (read a) (read b)

structure Layer (State : Type*) where
  sparse : Transform State
  dense : Transform State

def Layer.mixed (step : Layer State) (boundary : ℕ) : Transform State := fun input i =>
  if i < boundary then step.sparse input i else step.dense input i

/-- An exact hybrid layer agrees with its sparse branch before the fixed switch. -/
theorem mixed_layer_uses_sparse_prefix (step : Layer State) (boundary : ℕ) (input : Sequence State) :
    agree boundary (step.mixed boundary input) (step.sparse input) := by
  intro i hi
  simp [Layer.mixed, hi]

/-- At and after the switch, a hybrid layer uses the dense branch on the same input. -/
theorem mixed_layer_uses_dense_tail (step : Layer State) (boundary i : ℕ) (input : Sequence State)
    (inside : boundary ≤ i) : step.mixed boundary input i = step.dense input i := by
  simp [Layer.mixed, not_lt.mpr inside]

/-- A fixed rowwise switch between causal implementations is causal. -/
theorem mixed_layer_causal (step : Layer State) (boundary : ℕ)
    (sparse : causal step.sparse) (dense : causal step.dense) : causal (step.mixed boundary) := by
  intro cutoff a b common i hi
  by_cases earlier : i < boundary
  · simpa only [Layer.mixed, if_pos earlier] using sparse cutoff a b common i hi
  · simpa only [Layer.mixed, if_neg earlier] using dense cutoff a b common i hi

def run (choose : Layer State → Transform State) : List (Layer State) → Transform State
  | [], input => input
  | step :: rest, input => run choose rest (choose step input)

/-- The complete hybrid stack preserves causal dependence on the observed input prefix. -/
theorem mixed_stack_causal (steps : List (Layer State)) (boundary : ℕ)
    (sound : ∀ step ∈ steps, causal step.sparse ∧ causal step.dense) :
    causal (run (fun step => step.mixed boundary) steps) := by
  induction steps with
  | nil => intro _ _ _ common; exact common
  | cons step rest ih =>
      intro cutoff a b common
      obtain ⟨hs, hd⟩ := sound step (List.mem_cons_self)
      exact ih (fun prev hp => sound prev (List.mem_cons_of_mem _ hp)) cutoff _ _
        (mixed_layer_causal step boundary hs hd cutoff a b common)

/-- A layerwise tail change leaves the earlier full-stack hidden states exactly unchanged. -/
theorem mixed_stack_preserves_sparse_prefix (steps : List (Layer State)) (boundary : ℕ)
    (alternate reference : Sequence State) (inputs : agree boundary alternate reference)
    (sound : ∀ step ∈ steps, causal step.sparse) :
    agree boundary (run (fun step => step.mixed boundary) steps alternate)
      (run Layer.sparse steps reference) := by
  induction steps generalizing alternate reference with
  | nil => exact inputs
  | cons step rest ih =>
      have agreed : agree boundary (step.mixed boundary alternate) (step.sparse reference) := by
        intro i hi
        exact (mixed_layer_uses_sparse_prefix step boundary alternate i hi).trans
          (sound step List.mem_cons_self boundary alternate reference inputs i hi)
      exact ih _ _ agreed (fun prev hp => sound prev (List.mem_cons_of_mem _ hp))

def densePairs (earlier rows : ℕ) : ℕ :=
  ∑ i ∈ Finset.range rows, (earlier + i + 1)

/-- Each suffix row includes one more allowed key than the preceding row. -/
theorem twice_dense_tail_pairs (earlier rows : ℕ) :
    2 * densePairs earlier rows = rows * (2 * earlier + rows + 1) := by
  induction rows with
  | zero => simp [densePairs]
  | succ rows ih =>
      simp only [densePairs, Finset.sum_range_succ, Nat.mul_add] at *
      rw [ih]
      ring

/-- The last eight rows in all layers and the last sixteen in half the layers
    have the same query-layer count, with a fixed difference in causal pairs. -/
theorem last_eight_all_layers_vs_sixteen_half (earlier : ℕ) :
    32 * densePairs (earlier + 8) 8 = 16 * densePairs earlier 16 + 1024 := by
  have narrow := twice_dense_tail_pairs (earlier + 8) 8
  have wide := twice_dense_tail_pairs earlier 16
  omega

/-- A 32-query window at 8,192 tokens uses 261,648 dense causal token pairs per head. -/
theorem fixed_eight_k_dense_tail_count : densePairs 8160 32 = 261648 := by
  have h := twice_dense_tail_pairs 8160 32
  norm_num at h
  omega

/-- The two windows have equal causal dot work when their start positions have the same sum. -/
theorem paired_windows_equal_causal_work (left right controlLeft controlRight width : ℕ)
    (balanced : left + right = controlLeft + controlRight) :
    densePairs left width + densePairs right width =
      densePairs controlLeft width + densePairs controlRight width := by
  have combined (a b : ℕ) :
      2 * (densePairs a width + densePairs b width) =
        width * (2 * (a + b) + 2 * width + 2) := by
    rw [Nat.mul_add, twice_dense_tail_pairs, twice_dense_tail_pairs]
    ring
  have h := (combined left right).trans
    (by rw [balanced, ← combined controlLeft controlRight])
  omega

/-- Symmetric outward displacements preserve the total valid key length of both packed segments. -/
theorem balanced_window_displacement (start width offset : ℕ) (within : offset ≤ start) :
    (start - offset + width) + (start + width + offset + width) =
      (start + width) + (start + width + width) := by omega

/-- Moving a dense segment later adds one allowed pair per row per index shifted. -/
theorem window_shift_adds_causal_work (start width shift : ℕ) :
    densePairs (start + shift) width = densePairs start width + width * shift := by
  have h : 2 * densePairs (start + shift) width = 2 * (densePairs start width + width * shift) := by
    rw [Nat.mul_add, twice_dense_tail_pairs, twice_dense_tail_pairs]
    ring
  omega

/-- Switching between two causal implementations at fixed rows preserves causal dependence. -/
theorem fixed_row_switch_causal (step : Layer State) (select : ℕ → Bool)
    (sparse : causal step.sparse) (dense : causal step.dense) :
    causal (fun input i => if select i then step.dense input i else step.sparse input i) := by
  intro cutoff a b common i hi
  cases selected : select i
  · simpa [selected] using sparse cutoff a b common i hi
  · simpa [selected] using dense cutoff a b common i hi

/-- The prefix and response ranges used by the 24-token cap are entirely inside the 32-query window. -/
theorem response_queries_are_inside_window (i : ℕ) (starts : 8192 - 24 - 1 ≤ i) (ends : i < 8192) :
    8192 - 32 ≤ i ∧ i < 8192 := by omega

/-- The absolute query for every generated token fits the dense suffix of
each logical row, even when prompt lengths differ between rows. -/
theorem greedy_query_inside_fixed_tail (prompt cap tail step : ℕ)
    (nonemptyPrompt : 0 < prompt) (duringResponse : step < cap) (wideTail : cap + 1 ≤ tail) :
    prompt + cap - tail ≤ prompt + step - 1 ∧ prompt + step - 1 < prompt + cap := by omega

/-- A static cache whose padding is excluded by each row's logical length
gives the same normalized weighted read as a physically cropped prefix. -/
theorem masked_static_prefix_read (logicalLength capacity : ℕ) (fits : logicalLength ≤ capacity)
    (weight value : ℕ → ℝ) :
    (∑ i ∈ (Finset.range capacity).filter (fun i => i < logicalLength), weight i * value i) /
        (∑ i ∈ (Finset.range capacity).filter (fun i => i < logicalLength), weight i) =
      (∑ i ∈ Finset.range logicalLength, weight i * value i) /
        (∑ i ∈ Finset.range logicalLength, weight i) := by
  have valid : (Finset.range capacity).filter (fun i => i < logicalLength) = Finset.range logicalLength := by
    ext i
    simp only [Finset.mem_filter, Finset.mem_range]
    omega
  rw [valid]

/-- Compacting only old keys preserves the causal mask for every retained suffix key.
    The packing premise states how an old key or a suffix key is addressed. -/
theorem packed_old_key_removal_preserves_causal_mask
    (start removed offset original packed : ℕ) (fits : removed ≤ start)
    (position : if original < start then packed < start - removed else packed + removed = original) :
    packed ≤ start - removed + offset ↔ original ≤ start + offset := by
  by_cases old : original < start
  · simp only [if_pos old] at position
    omega
  · simp only [if_neg old] at position
    omega

/-- Each dropped key precedes all the dense rows. Its removal saves one dot
    product in each row while leaving the count of dense rows fixed. -/
theorem dense_pairs_after_old_key_removal (start removed rows : ℕ) (fits : removed ≤ start) :
    densePairs start rows = densePairs (start - removed) rows + rows * removed := by
  have partition : start - removed + removed = start := Nat.sub_add_cancel fits
  simpa only [partition] using window_shift_adds_causal_work (start - removed) rows removed

/-- The dense work for a joined prefix and suffix is the sum of their query ranges. -/
theorem dense_pairs_join (earlier suffix : ℕ) :
    densePairs 0 (earlier + suffix) = densePairs 0 earlier + densePairs earlier suffix := by
  have doubled : 2 * densePairs 0 (earlier + suffix) =
      2 * (densePairs 0 earlier + densePairs earlier suffix) := by
    rw [Nat.mul_add, twice_dense_tail_pairs, twice_dense_tail_pairs, twice_dense_tail_pairs]
    ring
  omega

/-- Sharing the causal prefix between two continuations saves exactly one full prefix prefill. -/
theorem paired_prefix_reuse_work (earlier first second : ℕ) :
    densePairs 0 (earlier + first) + densePairs 0 (earlier + second) =
      densePairs 0 earlier + densePairs earlier first + densePairs earlier second + densePairs 0 earlier := by
  rw [dense_pairs_join earlier first, dense_pairs_join earlier second]
  ring

end KAM.ResponseTailWindow

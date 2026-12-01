import Mathlib.Data.List.Basic

/-!
Exact compaction of fixed-mask causal sequences. Each retained row carries its
original position, and each layer receives its own state and ordered allowed
predecessor states. Numerical execution is a separate question.
-/

namespace KAM.CausalVisibleCompaction

universe u v

abbrev Row (State : Type u) := ℕ × State
abbrev Rows (State : Type u) := List (Row State)

variable {State : Type u} {Result : Type v}

/-- Remove invisible rows while preserving their original identities and order. -/
def compact (visible : ℕ → Bool) (rows : Rows State) : Rows State :=
  rows.filter (fun row => visible row.1)

/-- Causality uses original positions, with any additional fixed rule applied per layer. -/
def predecessors (allow : ℕ → ℕ → Bool) (query : ℕ) (rows : Rows State) : Rows State :=
  rows.filter (fun row => row.1.ble query && allow query row.1)

/-- Full-width evaluation excludes invisible keys in addition to causal masking. -/
def maskedPredecessors (visible : ℕ → Bool) (allow : ℕ → ℕ → Bool)
    (query : ℕ) (rows : Rows State) : Rows State :=
  rows.filter (fun row => visible row.1 && (row.1.ble query && allow query row.1))

/-- Equality of ordered lists, including each key's unchanged absolute position. -/
theorem predecessors_compact (visible : ℕ → Bool) (allow : ℕ → ℕ → Bool)
    (query : ℕ) (rows : Rows State) :
    predecessors allow query (compact visible rows) = maskedPredecessors visible allow query rows := by
  simp only [predecessors, compact, maskedPredecessors, List.filter_filter]
  apply List.filter_congr
  intro row _
  exact Bool.and_comm _ _

/-- A position-preserving state transformation commutes with restriction. -/
theorem compact_map_states (visible : ℕ → Bool)
    (f : ℕ → State → State) (rows : Rows State) :
    compact visible (rows.map (fun row => (row.1, f row.1 row.2))) =
      (compact visible rows).map (fun row => (row.1, f row.1 row.2)) := by
  simp only [compact, List.filter_map, Function.comp_def]

/-- Position tags of the compacted list are precisely the selected old tags in original order. -/
theorem compact_positions (visible : ℕ → Bool) (rows : Rows State) :
    (compact visible rows).map Prod.fst = (rows.map Prod.fst).filter visible := by
  simp only [compact, List.filter_map, Function.comp_def]

/-- All interactions between different rows enter through `update`'s predecessor list. -/
structure Layer (State : Type u) where
  allow : ℕ → ℕ → Bool
  update : ℕ → State → Rows State → State

/-- Evaluate every position, masking the selected keys at this layer. -/
def maskedLayer (visible : ℕ → Bool) (layer : Layer State) (rows : Rows State) : Rows State :=
  rows.map (fun row => (row.1, layer.update row.1 row.2
    (maskedPredecessors visible layer.allow row.1 rows)))

/-- Evaluate only physically present positions, with their original causal tags. -/
def compactLayer (layer : Layer State) (rows : Rows State) : Rows State :=
  rows.map (fun row => (row.1, layer.update row.1 row.2
    (predecessors layer.allow row.1 rows)))

/-- A full masked layer restricted to visible outputs equals a compact layer. -/
theorem compact_maskedLayer (visible : ℕ → Bool) (layer : Layer State) (rows : Rows State) :
    compact visible (maskedLayer visible layer rows) = compactLayer layer (compact visible rows) := by
  unfold maskedLayer compactLayer
  rw [compact_map_states visible
    (fun q state => layer.update q state (maskedPredecessors visible layer.allow q rows)) rows]
  apply List.map_congr_left
  intro row _
  rw [predecessors_compact]

/-- Full-width execution with the same visibility predicate at all depths. -/
def runMasked (visible : ℕ → Bool) (layers : List (Layer State)) (rows : Rows State) : Rows State :=
  layers.foldl (fun acc layer => maskedLayer visible layer acc) rows

/-- Each layer runs on the compact carrier and may have its own fixed causal rule. -/
def runCompact (layers : List (Layer State)) (rows : Rows State) : Rows State :=
  layers.foldl (fun acc layer => compactLayer layer acc) rows

/-- Exact equality at arbitrary layer depth. -/
theorem compact_runMasked (visible : ℕ → Bool) (layers : List (Layer State)) (rows : Rows State) :
    compact visible (runMasked visible layers rows) = runCompact layers (compact visible rows) := by
  induction layers generalizing rows with
  | nil => rfl
  | cons layer rest ih =>
      simp only [runMasked, runCompact, List.foldl_cons]
      change compact visible (runMasked visible rest (maskedLayer visible layer rows)) =
        runCompact rest (compactLayer layer (compact visible rows))
      rw [ih, compact_maskedLayer]

/-- Any deterministic readout restricted to the visible ordered carrier agrees. -/
theorem visible_readout_eq (visible : ℕ → Bool) (layers : List (Layer State))
    (rows : Rows State) (readout : Rows State → Result) :
    readout (compact visible (runMasked visible layers rows)) =
      readout (runCompact layers (compact visible rows)) :=
  congrArg readout (compact_runMasked visible layers rows)

/-- First value with a given tag, with intended applications using unique tags. -/
def lookup (tag : ℕ) (rows : Rows State) : Option State :=
  (rows.find? (fun row => row.1 == tag)).map Prod.snd

/-- A retained tag gives the same output by direct positional lookup. -/
theorem lookup_compact (visible : ℕ → Bool) (tag : ℕ) (ht : visible tag = true)
    (rows : Rows State) : lookup tag (compact visible rows) = lookup tag rows := by
  unfold lookup compact
  rw [List.find?_filter]
  have hp : (fun row : Row State => decide (visible row.1 = true ∧ (row.1 == tag) = true)) =
      (fun row : Row State => row.1 == tag) := by
    funext row
    by_cases same : row.1 = tag
    · simp [same, ht]
    · simp [same]
  rw [hp]

theorem lookup_runCompact_eq (visible : ℕ → Bool) (layers : List (Layer State))
    (rows : Rows State) (tag : ℕ) (ht : visible tag = true) :
    lookup tag (runCompact layers (compact visible rows)) = lookup tag (runMasked visible layers rows) := by
  rw [← compact_runMasked, lookup_compact _ _ ht]

/-- Invalid padding lies outside the list of original absolute-position rows. -/
def validRows (rows : List (Option (Row State))) : Rows State :=
  rows.filterMap id

/-- Strip padding and visibility-filter real rows in one stable traversal. -/
def compactPadded (visible : ℕ → Bool) (rows : List (Option (Row State))) : Rows State :=
  rows.filterMap (fun row => row.filter (fun r => visible r.1))

/-- Removing invalid padding and then compacting agrees with the single traversal. -/
theorem compact_validRows (visible : ℕ → Bool) (rows : List (Option (Row State))) :
    compact visible (validRows rows) = compactPadded visible rows := by
  induction rows with
  | nil => rfl
  | cons row rows ih =>
      cases row with
      | none => simpa [validRows, compactPadded, compact] using ih
      | some row =>
          by_cases h : visible row.1 = true <;>
            simp [validRows, compactPadded, compact, h, Option.filter] at ih ⊢ <;>
            simp [ih]

/-- Replacing old position tags by compact indices is a change of model input. -/
def renumberFrom : ℕ → Rows State → Rows State
  | _, [] => []
  | start, row :: rows => (start, row.2) :: renumberFrom (start + 1) rows

/-- A genuinely relative-position update can detect a gap in retained positions. -/
def firstKeyLag : Layer ℕ where
  allow := fun _ _ => true
  update := fun query _ keys => query - ((keys.head?).map Prod.fst).getD query

/-- Physically deleting the middle row is exact. Closing its absolute-position gap changes lag. -/
theorem renumbering_can_change_relative_readout :
    let rows : Rows ℕ := [(0, 8), (1, 4), (2, 9)]
    let visible : ℕ → Bool := fun p => p != 1
    let layers := [firstKeyLag]
    let extract := fun finalRows : Rows ℕ => finalRows.getLast?.map Prod.snd
    extract (runMasked visible layers rows) = some 2 ∧
      extract (runCompact layers (compact visible rows)) = some 2 ∧
        extract (runCompact layers (renumberFrom 0 (compact visible rows))) = some 1 := by
  decide

end KAM.CausalVisibleCompaction

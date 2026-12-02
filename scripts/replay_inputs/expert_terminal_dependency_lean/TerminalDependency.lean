import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Normed.Module.Basic

namespace KAM.TerminalDependency

variable {Row A B Value : Type*}

/-- Read just the registered rows, retaining their original row identities. -/
def selectRows (kept : Finset Row) (x : Row → A) : (↥kept → A) :=
  fun i => x i

/-- Applying a different function at each row commutes with selection. -/
theorem select_map_rows (kept : Finset Row) (rowMap : Row → A → B) (x : Row → A) :
    selectRows kept (fun i => rowMap i (x i)) =
      fun i : ↥kept => rowMap i (selectRows kept x i) := rfl

/-- The rows outside a mask are irrelevant exactly when the objective factors through it. -/
theorem factors_through_mask_iff (kept : Finset Row) (defaultRows : Row → A)
    (objective : (Row → A) → Value) :
    (∃ read : (↥kept → A) → Value, objective = read ∘ selectRows kept) ↔
      ∀ x y, (∀ i ∈ kept, x i = y i) → objective x = objective y := by
  constructor
  · rintro ⟨read, rfl⟩ x y equal
    exact congrArg read (funext fun i => equal i i.property)
  · intro invariant
    classical
    let restore (chosen : ↥kept → A) (i : Row) : A :=
      if h : i ∈ kept then chosen ⟨i, h⟩ else defaultRows i
    refine ⟨fun chosen => objective (restore chosen), ?_⟩
    funext x
    apply invariant
    intro i hi
    simp [selectRows, restore, hi]

/-- A rowwise suffix followed by an arbitrary loss of the selected outputs. -/
def rowObjective (kept : Finset Row) (rowMap : Row → A → B)
    (loss : (↥kept → B) → Value) (x : Row → A) : Value :=
  loss (selectRows kept (fun i => rowMap i (x i)))

/-- No change of the omitted rows can affect a loss of selected rowwise outputs. -/
theorem row_objective_invariant (kept : Finset Row) (rowMap : Row → A → B)
    (loss : (↥kept → B) → Value) (x y : Row → A)
    (unchanged : ∀ i ∈ kept, x i = y i) :
    rowObjective kept rowMap loss x = rowObjective kept rowMap loss y := by
  have factors : ∃ read : (↥kept → A) → Value,
      rowObjective kept rowMap loss = read ∘ selectRows kept := by
    refine ⟨fun chosen => loss (fun i => rowMap i (chosen i)), ?_⟩
    funext chosen
    exact congrArg loss (select_map_rows kept rowMap chosen)
  exact (factors_through_mask_iff kept x (rowObjective kept rowMap loss)).mp factors x y unchanged

/-- For each member of a finite batch, register its final position. -/
def terminalRows (Batch : Type*) [Fintype Batch] [DecidableEq Batch] (widthPred : ℕ) :
    Finset (Batch × Fin (widthPred + 1)) :=
  Finset.univ.filter (fun i => i.2 = Fin.last widthPred)

/-- A terminal-position objective depends on the final row of each sequence. -/
theorem terminal_objective_invariant {Batch : Type*} [Fintype Batch] [DecidableEq Batch]
    (widthPred : ℕ) (rowMap : Batch × Fin (widthPred + 1) → A → B)
    (loss : (↥(terminalRows Batch widthPred) → B) → Value)
    (x y : Batch × Fin (widthPred + 1) → A)
    (agreement : ∀ b, x (b, Fin.last widthPred) = y (b, Fin.last widthPred)) :
    rowObjective (terminalRows Batch widthPred) rowMap loss x =
      rowObjective (terminalRows Batch widthPred) rowMap loss y := by
  apply row_objective_invariant
  rintro ⟨b, j⟩ hj
  have h : j = Fin.last widthPred := (Finset.mem_filter.mp hj).2
  simpa [h] using agreement b

section Perturbations

variable {E : Type*} [AddCommMonoid E] [Module ℝ E]

/-- The objective is constant on an entire line whose direction vanishes on the mask. -/
theorem row_objective_constant_along_omitted
    (kept : Finset Row) (rowMap : Row → E → B) (loss : (↥kept → B) → Value)
    (x direction : Row → E) (zeroOnKept : ∀ i ∈ kept, direction i = 0) (step : ℝ) :
    rowObjective kept rowMap loss (x + step • direction) = rowObjective kept rowMap loss x := by
  apply row_objective_invariant
  intro i hi
  simp [zeroOnKept i hi]

/-- The one-dimensional derivative along any omitted direction exists and is zero. -/
theorem row_objective_hasDerivAt_omitted
    (kept : Finset Row) (rowMap : Row → E → B) (loss : (↥kept → B) → ℝ)
    (x direction : Row → E) (zeroOnKept : ∀ i ∈ kept, direction i = 0) (atStep : ℝ) :
    HasDerivAt (fun step : ℝ => rowObjective kept rowMap loss (x + step • direction)) 0 atStep := by
  have constant : (fun step : ℝ => rowObjective kept rowMap loss (x + step • direction)) =
      fun _ : ℝ => rowObjective kept rowMap loss x :=
    funext (row_objective_constant_along_omitted kept rowMap loss x direction zeroOnKept)
  rw [constant]
  exact hasDerivAt_const atStep _

end Perturbations

/-- Change just one scalar coordinate at one row. -/
def coordinateDirection {Coordinate : Type*} [DecidableEq Row] [DecidableEq Coordinate]
    (row : Row) (coordinate : Coordinate) : Row → Coordinate → ℝ :=
  fun i j => if i = row ∧ j = coordinate then 1 else 0

private theorem coordinate_direction_zero_on_kept {Coordinate : Type*}
    [DecidableEq Row] [DecidableEq Coordinate]
    (kept : Finset Row) (omitted : Row) (coordinate : Coordinate) (outside : omitted ∉ kept) :
    ∀ i ∈ kept, coordinateDirection omitted coordinate i = 0 := by
  intro i hi
  have different : i ≠ omitted := fun h => outside (h ▸ hi)
  funext j
  simp [coordinateDirection, different]

/-- Adding any scalar to one omitted coordinate leaves the whole objective unchanged. -/
theorem omitted_coordinate_invariant {Coordinate : Type*} [DecidableEq Row] [DecidableEq Coordinate]
    (kept : Finset Row) (rowMap : Row → (Coordinate → ℝ) → B)
    (loss : (↥kept → B) → Value) (x : Row → Coordinate → ℝ)
    (omitted : Row) (coordinate : Coordinate) (outside : omitted ∉ kept) (step : ℝ) :
    rowObjective kept rowMap loss (x + step • coordinateDirection omitted coordinate) =
      rowObjective kept rowMap loss x :=
  row_objective_constant_along_omitted kept rowMap loss x (coordinateDirection omitted coordinate)
    (coordinate_direction_zero_on_kept kept omitted coordinate outside) step

/-- Each omitted scalar coordinate has zero partial derivative, regardless of the row maps. -/
theorem omitted_coordinate_hasDerivAt {Coordinate : Type*} [DecidableEq Row] [DecidableEq Coordinate]
    (kept : Finset Row) (rowMap : Row → (Coordinate → ℝ) → B)
    (loss : (↥kept → B) → ℝ) (x : Row → Coordinate → ℝ)
    (omitted : Row) (coordinate : Coordinate) (outside : omitted ∉ kept) (atStep : ℝ) :
    HasDerivAt (fun step : ℝ =>
      rowObjective kept rowMap loss (x + step • coordinateDirection omitted coordinate)) 0 atStep :=
  row_objective_hasDerivAt_omitted kept rowMap loss x (coordinateDirection omitted coordinate)
    (coordinate_direction_zero_on_kept kept omitted coordinate outside) atStep

/-- If the full objective is Fréchet differentiable, its linear derivative annihilates the
whole omitted subspace. This assumes differentiability of the full objective only here. -/
theorem fderiv_annihilates_omitted [Fintype Row] {E : Type*}
    [NormedAddCommGroup E] [NormedSpace ℝ E]
    (kept : Finset Row) (rowMap : Row → E → B) (loss : (↥kept → B) → ℝ)
    (x direction : Row → E) (D : (Row → E) →L[ℝ] ℝ)
    (fullDerivative : HasFDerivAt (rowObjective kept rowMap loss) D x)
    (zeroOnKept : ∀ i ∈ kept, direction i = 0) : D direction = 0 := by
  have line : HasDerivAt (fun step : ℝ => x + step • direction) direction 0 := by
    simpa only [one_smul] using ((hasDerivAt_id (0 : ℝ)).smul_const direction).const_add x
  have slope := fullDerivative.comp_hasDerivAt_of_eq (x := (0 : ℝ)) line (by simp)
  exact slope.unique (row_objective_hasDerivAt_omitted kept rowMap loss x direction zeroOnKept 0)

section TwoRows

/-- False is the earlier row. Only the later row, true, is registered. -/
def laterOnly : Finset Bool := {true}

def changeEarlier (step : ℝ) (i : Bool) : ℝ := if i then 0 else step

/-- A cross-token path can move the earlier-row change into the registered later row. -/
def mixForward (x : Bool → ℝ) (i : Bool) : ℝ :=
  if i then x true + x false else x false

def mixedLaterLoss (x : Bool → ℝ) : ℝ := mixForward x true

/-- The suffix is the identity, but an auxiliary term reads the earlier row too. -/
def laterPlusAuxiliaryLoss (x : Bool → ℝ) : ℝ := x true + x false

private theorem earlier_change_agrees_on_mask (step : ℝ) :
    selectRows laterOnly (changeEarlier step) = selectRows laterOnly (changeEarlier 0) := by
  funext i
  have h : (i : Bool) = true := Finset.mem_singleton.mp i.property
  simp [selectRows, changeEarlier, h]

theorem earlier_mixing_counterexample :
    (∀ step : ℝ, selectRows laterOnly (changeEarlier step) = selectRows laterOnly (changeEarlier 0)) ∧
      mixedLaterLoss (changeEarlier 1) ≠ mixedLaterLoss (changeEarlier 0) ∧
      HasDerivAt (fun step : ℝ => mixedLaterLoss (changeEarlier step)) 1 0 := by
  refine ⟨earlier_change_agrees_on_mask, by simp [mixedLaterLoss, mixForward, changeEarlier], ?_⟩
  simpa [mixedLaterLoss, mixForward, changeEarlier] using hasDerivAt_id (0 : ℝ)

theorem auxiliary_objective_counterexample :
    (∀ step : ℝ, selectRows laterOnly (changeEarlier step) = selectRows laterOnly (changeEarlier 0)) ∧
      laterPlusAuxiliaryLoss (changeEarlier 1) ≠ laterPlusAuxiliaryLoss (changeEarlier 0) ∧
      HasDerivAt (fun step : ℝ => laterPlusAuxiliaryLoss (changeEarlier step)) 1 0 := by
  refine ⟨earlier_change_agrees_on_mask, by simp [laterPlusAuxiliaryLoss, changeEarlier], ?_⟩
  simpa [laterPlusAuxiliaryLoss, changeEarlier] using hasDerivAt_id (0 : ℝ)

end TwoRows

end KAM.TerminalDependency

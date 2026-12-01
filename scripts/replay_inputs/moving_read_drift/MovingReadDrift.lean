import Mathlib.Analysis.InnerProductSpace.Orthogonal
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Finite scalar-output drift when the protected read changes with time.

The parameter increments and coefficients can be those of any realized path.
Only the stated inner-product protection and exact real arithmetic enter.
-/

noncomputable section

namespace KAM.MovingReadDrift

open scoped BigOperators InnerProductSpace
open Submodule

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

def statePath (start : E) (increment : ℕ → E) : ℕ → E
  | 0 => start
  | t + 1 => statePath start increment t + increment t

/-- With the current coefficient protected, the historical read changes only
through the difference between the historical and current coefficients. -/
theorem historical_one_step_drift (old current w delta : E)
    (stepSafe : ⟪current, delta⟫_ℝ = 0) :
    ⟪old, w + delta⟫_ℝ - ⟪old, w⟫_ℝ = ⟪old - current, delta⟫_ℝ := by
  simp only [inner_add_right, inner_sub_left, stepSafe, sub_zero]
  ring

/-- Exact finite drift for the same historical read throughout the path. -/
theorem historical_path_drift (old : E) (current : ℕ → E) (start : E)
    (increment : ℕ → E) (horizon : ℕ)
    (stepSafe : ∀ t < horizon, ⟪current t, increment t⟫_ℝ = 0) :
    ⟪old, statePath start increment horizon⟫_ℝ - ⟪old, start⟫_ℝ =
      ∑ t ∈ Finset.range horizon, ⟪old - current t, increment t⟫_ℝ := by
  calc
    _ = ∑ t ∈ Finset.range horizon,
          (⟪old, statePath start increment (t+1)⟫_ℝ - ⟪old, statePath start increment t⟫_ℝ) :=
      (Finset.sum_range_sub (fun t => ⟪old, statePath start increment t⟫_ℝ) horizon).symm
    _ = _ := Finset.sum_congr rfl fun t ht =>
      historical_one_step_drift old (current t) (statePath start increment t) (increment t)
        (stepSafe t (Finset.mem_range.mp ht))

/-- The historical output budget uses the coefficient mismatch at each step. -/
theorem historical_path_drift_bound (old : E) (current : ℕ → E) (start : E)
    (increment : ℕ → E) (horizon : ℕ)
    (stepSafe : ∀ t < horizon, ⟪current t, increment t⟫_ℝ = 0) :
    |⟪old, statePath start increment horizon⟫_ℝ - ⟪old, start⟫_ℝ| ≤
      ∑ t ∈ Finset.range horizon, ‖old - current t‖ * ‖increment t‖ := by
  rw [historical_path_drift old current start increment horizon stepSafe]
  exact (Finset.abs_sum_le_sum_abs _ _).trans
    (Finset.sum_le_sum fun t _ => abs_real_inner_le_norm (old - current t) (increment t))

/-- At each step, any member of its protected span is an admissible reference
in the exact formula and norm budget. The spans can change arbitrarily. -/
theorem historical_drift_with_moving_spans (old : E) (spans : ℕ → Submodule ℝ E)
    (reference : ℕ → E) (start : E) (increment : ℕ → E) (horizon : ℕ)
    (inSpan : ∀ t < horizon, reference t ∈ spans t)
    (stepSafe : ∀ t < horizon, increment t ∈ (spans t)ᗮ) :
    (⟪old, statePath start increment horizon⟫_ℝ - ⟪old, start⟫_ℝ =
      ∑ t ∈ Finset.range horizon, ⟪old - reference t, increment t⟫_ℝ) ∧
    (|⟪old, statePath start increment horizon⟫_ℝ - ⟪old, start⟫_ℝ| ≤
      ∑ t ∈ Finset.range horizon, ‖old - reference t‖ * ‖increment t‖) := by
  have safe (t : ℕ) (ht : t < horizon) : ⟪reference t, increment t⟫_ℝ = 0 :=
    Submodule.inner_right_of_mem_orthogonal (inSpan t ht) (stepSafe t ht)
  exact ⟨historical_path_drift old reference start increment horizon safe,
    historical_path_drift_bound old reference start increment horizon safe⟩

/-- A realized read change is an extra drift term evaluated at the post-update state. -/
theorem moving_one_step_drift (current next w delta : E) :
    ⟪next, w + delta⟫_ℝ - ⟪current, w⟫_ℝ =
      ⟪current, delta⟫_ℝ + ⟪next - current, w + delta⟫_ℝ := by
  simp only [inner_sub_left, inner_add_right]
  ring

/-- The total realized-read drift includes parameter motion and coefficient motion. -/
theorem moving_path_drift (read : ℕ → E) (start : E) (increment : ℕ → E) (horizon : ℕ) :
    ⟪read horizon, statePath start increment horizon⟫_ℝ - ⟪read 0, start⟫_ℝ =
      ∑ t ∈ Finset.range horizon,
        (⟪read t, increment t⟫_ℝ +
         ⟪read (t+1) - read t, statePath start increment (t+1)⟫_ℝ) := by
  calc
    _ = ∑ t ∈ Finset.range horizon,
        (⟪read (t+1), statePath start increment (t+1)⟫_ℝ -
         ⟪read t, statePath start increment t⟫_ℝ) :=
      (Finset.sum_range_sub (fun t => ⟪read t, statePath start increment t⟫_ℝ) horizon).symm
    _ = _ := Finset.sum_congr rfl fun t _ =>
      moving_one_step_drift (read t) (read (t+1)) (statePath start increment t) (increment t)

/-- Exact per-step preservation leaves only the changing-read term. -/
theorem protected_moving_path_drift (read : ℕ → E) (start : E)
    (increment : ℕ → E) (horizon : ℕ)
    (stepSafe : ∀ t < horizon, ⟪read t, increment t⟫_ℝ = 0) :
    ⟪read horizon, statePath start increment horizon⟫_ℝ - ⟪read 0, start⟫_ℝ =
      ∑ t ∈ Finset.range horizon, ⟪read (t+1) - read t, statePath start increment (t+1)⟫_ℝ := by
  rw [moving_path_drift read start increment horizon]
  apply Finset.sum_congr rfl
  intro t ht
  rw [stepSafe t (Finset.mem_range.mp ht), zero_add]

/-- Exact protection of each current read still permits a cumulative
coefficient-motion budget for the realized read. -/
theorem protected_moving_path_drift_bound (read : ℕ → E) (start : E) (increment : ℕ → E)
    (horizon : ℕ) (stepSafe : ∀ t < horizon, ⟪read t, increment t⟫_ℝ = 0) :
    |⟪read horizon, statePath start increment horizon⟫_ℝ - ⟪read 0, start⟫_ℝ| ≤
      ∑ t ∈ Finset.range horizon, ‖read (t+1) - read t‖ * ‖statePath start increment (t+1)‖ := by
  rw [protected_moving_path_drift read start increment horizon stepSafe]
  exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun t _ =>
    abs_real_inner_le_norm (read (t+1) - read t) (statePath start increment (t+1)))

private abbrev Plane := EuclideanSpace ℝ (Fin 2)
private def axis (i : Fin 2) : Plane := EuclideanSpace.single i 1

private theorem axis_inner (i j : Fin 2) : ⟪axis i, axis j⟫_ℝ = if i = j then 1 else 0 := by
  rw [axis, EuclideanSpace.inner_single_left, axis, EuclideanSpace.single_apply]
  simp

/-- Each of two exact protected steps can preserve its own nonzero read, even
though both the historical read and the realized read move by one at the endpoint. -/
theorem switched_protection_endpoint_drift :
    let a := axis 0
    let b := axis 1
    let read : ℕ → Plane := fun t => if t = 1 then b else a
    let delta : ℕ → Plane := fun t => if t = 1 then a else b
    (∀ t < 2, read t ≠ 0 ∧ delta t ≠ 0 ∧
      ⟪read t, statePath 0 delta (t+1)⟫_ℝ = ⟪read t, statePath 0 delta t⟫_ℝ) ∧
    ⟪a, statePath 0 delta 2⟫_ℝ - ⟪a, (0 : Plane)⟫_ℝ = 1 ∧
    ⟪read 2, statePath 0 delta 2⟫_ℝ - ⟪read 0, (0 : Plane)⟫_ℝ = 1 := by
  have nonzero (i : Fin 2) : axis i ≠ 0 := by
    simp [axis, EuclideanSpace.single_eq_zero_iff]
  refine ⟨?_, ?_, ?_⟩
  · intro t small
    have cases' : t = 0 ∨ t = 1 := by omega
    rcases cases' with rfl | rfl <;>
      norm_num [statePath, inner_add_right, axis_inner, nonzero]
  · norm_num [statePath, inner_add_right, axis_inner]
  · norm_num [statePath, inner_add_right, axis_inner]

/-- The historical one-step Cauchy--Schwarz budget can be attained with both
a nonzero protected read and a nonzero update. -/
theorem historical_one_step_norm_bound_sharp :
    let current := axis 0
    let old := axis 0 + axis 1
    let delta := axis 1
    ⟪current, delta⟫_ℝ = 0 ∧
      |⟪old, (0 : Plane) + delta⟫_ℝ - ⟪old, (0 : Plane)⟫_ℝ| =
        ‖old - current‖ * ‖delta‖ ∧
      ‖old - current‖ * ‖delta‖ = 1 := by
  have normAxis (i : Fin 2) : ‖axis i‖ = 1 := by
    simp [axis, EuclideanSpace.norm_single]
  have subtract : axis 0 + axis 1 - axis 0 = axis 1 := by abel
  norm_num [inner_add_left, axis_inner, subtract, normAxis]

end KAM.MovingReadDrift

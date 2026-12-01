import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
### A one-hot least-squares control for online adaptation

For an observed source state, the design activates just one row. Each output coordinate
therefore solves a scalar regularized problem. The penalty is centered on a fixed prior.
All statements concern exact real arithmetic.
-/

namespace KAM.PrequentialRidge

open scoped BigOperators

noncomputable def cost {T : Type*} [Fintype T]
    (w y : T → ℝ) (penalty prior p : ℝ) : ℝ :=
  penalty * (p - prior) ^ 2 + ∑ t, w t * (p - y t) ^ 2

noncomputable def center {T : Type*} [Fintype T]
    (w y : T → ℝ) (penalty prior : ℝ) : ℝ :=
  (penalty * prior + ∑ t, w t * y t) / (penalty + ∑ t, w t)

theorem objective_expansion {T : Type*} [Fintype T]
    (w y : T → ℝ) (penalty prior p : ℝ) :
    cost w y penalty prior p =
      (penalty + ∑ t, w t) * p ^ 2 - 2 * (penalty * prior + ∑ t, w t * y t) * p +
      (penalty * prior ^ 2 + ∑ t, w t * y t ^ 2) := by
  have expanded :
      (∑ t, w t * (p - y t) ^ 2) =
        (∑ t, w t) * p ^ 2 - (∑ t, w t * y t) * (2 * p) + ∑ t, w t * y t ^ 2 := by
    simp only [Finset.sum_mul, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro t _
    ring
  rw [cost, expanded]
  ring

theorem objective_gap {T : Type*} [Fintype T]
    (w y : T → ℝ) (penalty prior p : ℝ) (h : penalty + ∑ t, w t ≠ 0) :
    cost w y penalty prior p - cost w y penalty prior (center w y penalty prior) =
      (penalty + ∑ t, w t) * (p - center w y penalty prior) ^ 2 := by
  have center_mass : penalty * prior + ∑ t, w t * y t =
      (penalty + ∑ t, w t) * center w y penalty prior := by
    unfold center
    field_simp
  rw [objective_expansion, objective_expansion, center_mass]
  ring

/-- Positive regularized mass gives the unique coordinate minimizer. -/
theorem unique_minimizer {T : Type*} [Fintype T]
    (w y : T → ℝ) (penalty prior p : ℝ) (h : 0 < penalty + ∑ t, w t)
    (different : p ≠ center w y penalty prior) :
    cost w y penalty prior (center w y penalty prior) < cost w y penalty prior p := by
  have positive : 0 < (penalty + ∑ t, w t) * (p - center w y penalty prior) ^ 2 :=
    mul_pos h (sq_pos_of_ne_zero (sub_ne_zero.mpr different))
  have exact_gap := objective_gap w y penalty prior p (ne_of_gt h)
  linarith

/-- A unit-weight observation has the same effect as a row-wise normalized update. -/
theorem unit_weight_update (mass current observation : ℝ) (h : 0 < mass) :
    (mass * current + observation) / (mass + 1) =
      current + (observation - current) / (mass + 1) := by
  have positive : 0 < mass + 1 := by positivity
  field_simp
  ring

/-- In a stationary categorical row, prior-centered ridge and prior count smoothing agree. -/
theorem categorical_count_equivalence (mass priorWeight priorCount observedCount : ℝ)
    (h : priorWeight ≠ 0) :
    (priorWeight * (priorCount / priorWeight) + observedCount) / (priorWeight + mass) =
      (priorCount + observedCount) / (priorWeight + mass) := by
  congr 1
  field_simp

end KAM.PrequentialRidge

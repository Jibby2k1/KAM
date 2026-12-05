import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace RecordOrbit

/-- Moving a record through a bijection of slots preserves the sum of the scores. -/
theorem orbit_total {n : ℕ} (position : Fin n ≃ Fin n) (w : Fin n → ℝ) :
    (∑ world : Fin n, w (position world)) = ∑ slot : Fin n, w slot := by
  exact Equiv.sum_comp position w

/-- A fixed allocation of mass has one quarter of its total on the true slot on average. -/
theorem four_slot_mean (position : Fin 4 ≃ Fin 4) (w : Fin 4 → ℝ) :
    (∑ world : Fin 4, w (position world)) / 4 =
      (∑ slot : Fin 4, w slot) / 4 := by
  rw [orbit_total]

/-- A deterministic fixed-slot pointer hits one of the four rotations. -/
theorem fixed_slot_accuracy (position : Fin 4 ≃ Fin 4) (slot : Fin 4) :
    (∑ world : Fin 4, if position world = slot then (1 : ℝ) else 0) / 4 =
      (1 : ℝ) / 4 := by
  rw [orbit_total position (fun j => if j = slot then (1 : ℝ) else 0)]
  simp

/-- Tying the gold row to the row that shares the observed field caps its mass at one half. -/
theorem one_field_mass_bound (gold neighbor off₁ off₂ : ℝ)
    (tie : gold = neighbor) (h₁ : 0 ≤ off₁) (h₂ : 0 ≤ off₂)
    (normalization : gold + neighbor + off₁ + off₂ ≤ 1) :
    gold ≤ (1 : ℝ) / 2 := by
  linarith

end RecordOrbit

#print axioms RecordOrbit.orbit_total
#print axioms RecordOrbit.four_slot_mean
#print axioms RecordOrbit.fixed_slot_accuracy
#print axioms RecordOrbit.one_field_mass_bound

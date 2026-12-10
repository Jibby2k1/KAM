import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace KAM.ObservationCeiling

/-- Within one observation cell, a sign preference contributes at most the
absolute aggregate advantage, even for a randomized choice. -/
theorem observer_le_abs (action aggregated : ℝ) (lo : -1 ≤ action) (hi : action ≤ 1) :
    action * aggregated ≤ |aggregated| := by
  by_cases h : 0 ≤ aggregated
  · simpa [abs_of_nonneg h] using mul_le_mul_of_nonneg_right hi h
  · have neg : aggregated ≤ 0 := le_of_not_ge h
    simpa [abs_of_nonpos neg, neg_mul] using mul_le_mul_of_nonpos_right lo neg

/-- A deterministic sign choice attains the observation-cell ceiling. -/
theorem observer_attains (aggregated : ℝ) :
    ∃ action : ℝ, (action = -1 ∨ action = 1) ∧ action * aggregated = |aggregated| := by
  by_cases h : 0 ≤ aggregated
  · exact ⟨1, Or.inr rfl, by simp [abs_of_nonneg h]⟩
  · have neg : aggregated ≤ 0 := le_of_not_ge h
    exact ⟨-1, Or.inl rfl, by simp [abs_of_nonpos neg]⟩

/-- For conflicting hidden outcomes with positive weights, the best observer's
value falls short by twice the smaller weighted advantage in this cell. -/
theorem conflicting_cell_gap (positive negative : ℝ)
    (hp : 0 < positive) (hn : 0 < negative) :
    positive + negative - |positive - negative| = 2 * min positive negative ∧
      |positive - negative| < positive + negative := by
  rcases le_total positive negative with h | h
  · rw [min_eq_left h, abs_of_nonpos (sub_nonpos.mpr h)]
    constructor <;> linarith
  · rw [min_eq_right h, abs_of_nonneg (sub_nonneg.mpr h)]
    constructor <;> linarith

/-- Refining one observation cell can only increase the attainable value. -/
theorem refinement_nondecreasing (left right : ℝ) :
    |left + right| ≤ |left| + |right| :=
  abs_add_le left right

/-- The refinement has zero effect when both new cells prefer the same action. -/
theorem refinement_same_sign (left right : ℝ)
    (same : (0 ≤ left ∧ 0 ≤ right) ∨ (left ≤ 0 ∧ right ≤ 0)) :
    |left + right| = |left| + |right| := by
  rcases same with ⟨hl, hr⟩ | ⟨hl, hr⟩
  · rw [abs_of_nonneg (add_nonneg hl hr), abs_of_nonneg hl, abs_of_nonneg hr]
  · rw [abs_of_nonpos (add_nonpos hl hr), abs_of_nonpos hl, abs_of_nonpos hr]
    ring

end KAM.ObservationCeiling

#print axioms KAM.ObservationCeiling.observer_le_abs
#print axioms KAM.ObservationCeiling.observer_attains
#print axioms KAM.ObservationCeiling.conflicting_cell_gap
#print axioms KAM.ObservationCeiling.refinement_nondecreasing
#print axioms KAM.ObservationCeiling.refinement_same_sign

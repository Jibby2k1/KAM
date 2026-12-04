import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Data.Real.Sqrt

/-!
A coordinate map can include rounding the interpolated up projection, casting
it, and adding the fixed residual. For increasing coordinate maps, the
magnitude of the resulting displacement from the stock row is monotone in
the nonnegative interpolation scale. The theorem allows plateaus.
-/

namespace KAM.RepresentedDose

open scoped BigOperators

/-- For either sign of the donor displacement, a monotone coordinate map has
monotone absolute displacement from the stock coordinate after interpolation. -/
theorem absolute_coordinate_movement (g : ℝ → ℝ) (ordered : Monotone g)
    (stock direction α β : ℝ) (start : 0 ≤ α) (scale : α ≤ β) :
    |g (stock + α * direction) - g stock| ≤ |g (stock + β * direction) - g stock| := by
  by_cases nonnegative : 0 ≤ direction
  · have first : g stock ≤ g (stock + α * direction) :=
      ordered (by linarith [mul_nonneg start nonnegative])
    have second : g (stock + α * direction) ≤ g (stock + β * direction) :=
      ordered (by linarith [mul_le_mul_of_nonneg_right scale nonnegative])
    rw [abs_of_nonneg (sub_nonneg.mpr first), abs_of_nonneg (sub_nonneg.mpr (first.trans second))]
    linarith
  · have negative : direction ≤ 0 := le_of_not_ge nonnegative
    have first : g (stock + α * direction) ≤ g stock :=
      ordered (by linarith [mul_nonpos_of_nonneg_of_nonpos start negative])
    have second : g (stock + β * direction) ≤ g (stock + α * direction) :=
      ordered (by linarith [mul_le_mul_of_nonpos_right scale negative])
    rw [abs_of_nonpos (sub_nonpos.mpr first), abs_of_nonpos (sub_nonpos.mpr (second.trans first))]
    linarith

/-- Taking a Euclidean norm over any finite bank of monotone coordinates
preserves that dose order. -/
theorem finite_dose_mono {I : Type*} (coordinates : Finset I) (g : I → ℝ → ℝ)
    (ordered : ∀ i, Monotone (g i)) (stock direction : I → ℝ)
    (α β : ℝ) (start : 0 ≤ α) (scale : α ≤ β) :
    Real.sqrt (∑ i ∈ coordinates, (g i (stock i + α * direction i) - g i (stock i)) ^ 2) ≤
      Real.sqrt (∑ i ∈ coordinates, (g i (stock i + β * direction i) - g i (stock i)) ^ 2) := by
  apply Real.sqrt_le_sqrt
  apply Finset.sum_le_sum
  intro i _
  have movement := absolute_coordinate_movement (g i) (ordered i) (stock i) (direction i) α β start scale
  have squares := pow_le_pow_left₀ (abs_nonneg _) movement 2
  simpa only [sq_abs] using squares

/-- A monotone coordinate map can jump over any dose strictly between zero and one. -/
noncomputable def step (t : ℝ) : ℝ := if 1 ≤ t then 1 else 0

theorem monotone_step : Monotone step := by
  intro x y h
  by_cases hy : 1 ≤ y
  · by_cases hx : 1 ≤ x
    · simp [step, hx, hy]
    · norm_num [step, hx, hy]
  · have hx : ¬1 ≤ x := fun hx => hy (hx.trans h)
    simp [step, hx, hy]

theorem step_skips_midpoint :
    (∀ t, |step t - step 0| ≠ (1 : ℝ) / 2) ∧ |step 1 - step 0| = 1 := by
  constructor
  · intro t
    by_cases ht : 1 ≤ t <;> norm_num [step, ht]
  · norm_num [step]

end KAM.RepresentedDose

#print axioms KAM.RepresentedDose.absolute_coordinate_movement
#print axioms KAM.RepresentedDose.finite_dose_mono

#print axioms KAM.RepresentedDose.monotone_step
#print axioms KAM.RepresentedDose.step_skips_midpoint

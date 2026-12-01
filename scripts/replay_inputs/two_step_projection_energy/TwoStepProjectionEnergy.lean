import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Two-dimensional energy for successive symmetric rank-one updates.

Vectors are coordinate pairs. The squared Euclidean norm is explicit, so
the proof uses only real polynomial identities and ordered-field inequalities.
-/

noncomputable section

namespace KAM.TwoStepProjectionEnergy

def squareNorm (x : ℝ × ℝ) : ℝ := x.1 ^ 2 + x.2 ^ 2

def dot (x y : ℝ × ℝ) : ℝ := x.1*y.1 + x.2*y.2

def determinant (x y : ℝ × ℝ) : ℝ := x.1*y.2 - x.2*y.1

def rowShear (first second : ℝ × ℝ) (scale : ℝ) : ℝ × ℝ :=
  (second.1 + scale*first.1, second.2 + scale*first.2)

def step (η : ℝ) (q z : ℝ × ℝ) : ℝ × ℝ :=
  rowShear q z (-η * dot q z)

def gramTrace (q₀ q₁ : ℝ × ℝ) : ℝ := squareNorm q₀ + squareNorm q₁

def measuredEnergy (q₀ q₁ z : ℝ × ℝ) : ℝ := dot q₀ z ^ 2 + dot q₁ z ^ 2

def gramAction (q₀ q₁ z : ℝ × ℝ) : ℝ × ℝ :=
  (dot q₀ z * q₀.1 + dot q₁ z * q₁.1, dot q₀ z * q₀.2 + dot q₁ z * q₁.2)

theorem square_norm_nonnegative (z : ℝ × ℝ) : 0 ≤ squareNorm z := by
  unfold squareNorm
  exact add_nonneg (sq_nonneg _) (sq_nonneg _)

/-- One step removes an exact multiple of the squared measured direction. -/
theorem step_energy_drop_exact (η : ℝ) (q z : ℝ × ℝ) :
    squareNorm z - squareNorm (step η q z) =
      η * (2 - η * squareNorm q) * dot q z ^ 2 := by
  unfold step rowShear squareNorm dot
  ring

/-- In the registered step and direction ranges, energy drop is at least
the step size times the squared measurement. -/
theorem step_energy_drop_at_least (η : ℝ) (q z : ℝ × ℝ)
    (stepNonneg : 0 ≤ η) (stepAtMostOne : η ≤ 1) (boundedRow : squareNorm q ≤ 1) :
    η * dot q z ^ 2 ≤ squareNorm z - squareNorm (step η q z) := by
  have product : η * squareNorm q ≤ 1 := by
    simpa only [mul_one] using (mul_le_mul_of_nonneg_left boundedRow stepNonneg).trans
      (show η * 1 ≤ 1 by simpa only [mul_one] using stepAtMostOne)
  have factor : 1 ≤ 2 - η * squareNorm q := by linarith only [product]
  rw [step_energy_drop_exact]
  simpa only [mul_one] using
    mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left factor stepNonneg) (sq_nonneg (dot q z))

/-- An addition of either sign along the first row preserves the determinant. -/
theorem determinant_row_shear (q₀ q₁ : ℝ × ℝ) (scale : ℝ) :
    determinant q₀ (rowShear q₀ q₁ scale) = determinant q₀ q₁ := by
  unfold determinant rowShear
  ring

/-- Moving the symmetric first step from the input to the second row gives
the same second measurement. -/
theorem measured_second_row (η : ℝ) (q₀ q₁ z : ℝ × ℝ) :
    dot q₁ (step η q₀ z) = dot (step η q₀ q₁) z := by
  unfold step rowShear dot
  ring

theorem measured_rows_same_determinant (η : ℝ) (q₀ q₁ : ℝ × ℝ) :
    determinant q₀ (step η q₀ q₁) = determinant q₀ q₁ :=
  determinant_row_shear q₀ q₁ _

/-- Each directional update is nonexpansive in squared energy. -/
theorem step_energy_nonincreasing (η : ℝ) (q z : ℝ × ℝ)
    (stepNonneg : 0 ≤ η) (stepAtMostOne : η ≤ 1) (boundedRow : squareNorm q ≤ 1) :
    squareNorm (step η q z) ≤ squareNorm z :=
  sub_nonneg.mp ((mul_nonneg stepNonneg (sq_nonneg _)).trans
    (step_energy_drop_at_least η q z stepNonneg stepAtMostOne boundedRow))

/-- Drop over both steps controls both sequential measurements. -/
theorem two_step_energy_drop (η : ℝ) (q₀ q₁ z : ℝ × ℝ)
    (stepNonneg : 0 ≤ η) (stepAtMostOne : η ≤ 1)
    (rowZeroBound : squareNorm q₀ ≤ 1) (rowOneBound : squareNorm q₁ ≤ 1) :
    η * (dot q₀ z ^ 2 + dot q₁ (step η q₀ z) ^ 2) ≤
      squareNorm z - squareNorm (step η q₁ (step η q₀ z)) := by
  have first := step_energy_drop_at_least η q₀ z stepNonneg stepAtMostOne rowZeroBound
  have second := step_energy_drop_at_least η q₁ (step η q₀ z) stepNonneg stepAtMostOne rowOneBound
  linarith only [first, second]

/-- For two rows, the trace-times-energy remainder is itself a square norm. -/
theorem two_row_gram_remainder (q₀ q₁ z : ℝ × ℝ) :
    gramTrace q₀ q₁ * measuredEnergy q₀ q₁ z - determinant q₀ q₁ ^ 2 * squareNorm z =
      squareNorm (gramAction q₀ q₁ z) := by
  unfold gramTrace measuredEnergy squareNorm determinant gramAction dot
  ring

theorem two_row_gram_bound_without_division (q₀ q₁ z : ℝ × ℝ) :
    determinant q₀ q₁ ^ 2 * squareNorm z ≤ gramTrace q₀ q₁ * measuredEnergy q₀ q₁ z := by
  apply sub_nonneg.mp
  rw [two_row_gram_remainder]
  exact square_norm_nonnegative _

/-- For positive Gram trace, the determinant squared divided by trace is
a certified lower energy factor. -/
theorem two_row_gram_lower (q₀ q₁ z : ℝ × ℝ) (tracePositive : 0 < gramTrace q₀ q₁) :
    determinant q₀ q₁ ^ 2 / gramTrace q₀ q₁ * squareNorm z ≤ measuredEnergy q₀ q₁ z := by
  rw [div_mul_eq_mul_div]
  apply (div_le_iff₀ tracePositive).2
  rw [mul_comm (measuredEnergy q₀ q₁ z)]
  exact two_row_gram_bound_without_division _ _ _

theorem two_step_energy_drop_from_trace (η : ℝ) (q₀ q₁ z : ℝ × ℝ)
    (stepNonneg : 0 ≤ η) (stepAtMostOne : η ≤ 1)
    (rowZeroBound : squareNorm q₀ ≤ 1) (rowOneBound : squareNorm q₁ ≤ 1)
    (tracePositive : 0 < gramTrace q₀ (step η q₀ q₁)) :
    η * (determinant q₀ q₁ ^ 2 / gramTrace q₀ (step η q₀ q₁) * squareNorm z) ≤
      squareNorm z - squareNorm (step η q₁ (step η q₀ z)) := by
  have lower := two_row_gram_lower q₀ (step η q₀ q₁) z tracePositive
  rw [measured_rows_same_determinant] at lower
  have drop := two_step_energy_drop η q₀ q₁ z stepNonneg stepAtMostOne rowZeroBound rowOneBound
  rw [measured_second_row] at drop
  exact (mul_le_mul_of_nonneg_left lower stepNonneg).trans drop

/-- Trace is at most two, giving a determinant-only bound for every pair,
including the case of zero trace. -/
theorem two_step_energy_drop_from_determinant (η : ℝ) (q₀ q₁ z : ℝ × ℝ)
    (stepNonneg : 0 ≤ η) (stepAtMostOne : η ≤ 1)
    (rowZeroBound : squareNorm q₀ ≤ 1) (rowOneBound : squareNorm q₁ ≤ 1) :
    η * (determinant q₀ q₁ ^ 2 * squareNorm z / 2) ≤
      squareNorm z - squareNorm (step η q₁ (step η q₀ z)) := by
  have rowBound := (step_energy_nonincreasing η q₀ q₁ stepNonneg stepAtMostOne rowZeroBound).trans rowOneBound
  have traceBound : gramTrace q₀ (step η q₀ q₁) ≤ 2 := by
    unfold gramTrace
    linarith only [add_le_add rowZeroBound rowBound]
  have measuredNonneg : 0 ≤ measuredEnergy q₀ (step η q₀ q₁) z :=
    add_nonneg (sq_nonneg _) (sq_nonneg _)
  have gram := (two_row_gram_bound_without_division q₀ (step η q₀ q₁) z).trans
    (mul_le_mul_of_nonneg_right traceBound measuredNonneg)
  rw [measured_rows_same_determinant] at gram
  have lower : determinant q₀ q₁ ^ 2 * squareNorm z / 2 ≤ measuredEnergy q₀ (step η q₀ q₁) z :=
    (div_le_iff₀ (by norm_num : (0 : ℝ) < 2)).2 (by
      rw [mul_comm (measuredEnergy q₀ (step η q₀ q₁) z)]
      exact gram)
  have drop := two_step_energy_drop η q₀ q₁ z stepNonneg stepAtMostOne rowZeroBound rowOneBound
  rw [measured_second_row] at drop
  exact (mul_le_mul_of_nonneg_left lower stepNonneg).trans drop

/-- A common direction changes the two coordinates along a line with
the given intercept. -/
theorem fixed_slope_step_invariant (e y pX pY τ : ℝ) (pYNonzero : pY ≠ 0) :
    (e - τ * pX) + (pX / pY) * (y + τ * pY) = e + (pX / pY) * y := by
  calc
    _ = e + (pX/pY)*y + τ*((pX/pY)*pY - pX) := by ring
    _ = _ := by rw [div_mul_cancel₀ _ pYNonzero, sub_self, mul_zero, add_zero]

theorem fixed_slope_step_monotone (e y pX pY η : ℝ)
    (initialError : 0 ≤ e) (stepNonneg : 0 ≤ η) (xNonneg : 0 ≤ pX) (yPositive : 0 < pY)
    (boundedStrength : η*pX ≤ 1) :
    0 ≤ e - (η*e)*pX ∧ e - (η*e)*pX ≤ e ∧ y ≤ y + (η*e)*pY ∧
      (e - (η*e)*pX) + (pX/pY)*(y + (η*e)*pY) = e + (pX/pY)*y := by
  have advance : 0 ≤ η*e := mul_nonneg stepNonneg initialError
  refine ⟨?_, sub_le_self _ (mul_nonneg advance xNonneg),
    le_add_of_nonneg_right (mul_nonneg advance yPositive.le),
    fixed_slope_step_invariant e y pX pY _ yPositive.ne'⟩
  rw [show e - (η*e)*pX = (1 - η*pX)*e by ring]
  exact mul_nonneg (sub_nonneg.mpr boundedStrength) initialError

/-- The intercept remains fixed along any finite sequence whose directions
share the same slope, even when their magnitudes vary. -/
theorem common_slope_path_invariant (e y pX pY stepScale : ℕ → ℝ) (slope : ℝ)
    (ratio : ∀ t, pX t = slope * pY t)
    (errorStep : ∀ t, e (t+1) = e t - stepScale t * pX t)
    (valueStep : ∀ t, y (t+1) = y t + stepScale t * pY t) (n : ℕ) :
    e n + slope * y n = e 0 + slope * y 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [errorStep n, valueStep n, ratio n, ← ih]
    ring

end KAM.TwoStepProjectionEnergy

import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-!
# Coordinate-invariant preconditioning of an affine head

Each output has a slope vector and an independent intercept. The theorem
concerns an exact real step, with an arbitrary fixed preconditioner diagonal
in the effective coordinates. It does not equate two optimizers whose
diagonals were fitted in different coordinates.
-/

namespace KAM.AffinePreconditionerCongruence

open scoped BigOperators

variable {ι : Type*} [Fintype ι]

def dualSlope (μ g : ι → ℝ) (n : ℝ) : ι → ℝ :=
  fun i => g i - μ i * n

def centeredSlopeStep (d μ u : ι → ℝ) (n : ℝ) : ι → ℝ :=
  fun i => d i * (u i + μ i * n)

def centeredBiasStep (db : ℝ) (d μ u : ι → ℝ) (n : ℝ) : ℝ :=
  db * n + ∑ i, μ i * centeredSlopeStep d μ u n i

def effectiveBiasStep (μ δ : ι → ℝ) (b : ℝ) : ℝ :=
  b - ∑ i, μ i * δ i

def diagonalCenteredBias (db : ℝ) (d μ : ι → ℝ) : ℝ :=
  db + ∑ i, d i * (μ i)^2

def quadraticInCenteredCoordinates (db : ℝ) (d μ u : ι → ℝ) (n : ℝ) : ℝ :=
  (∑ i, u i * centeredSlopeStep d μ u n i) +
    n * centeredBiasStep db d μ u n

omit [Fintype ι] in
theorem dual_slope_round_trip (μ g : ι → ℝ) (n : ℝ) :
    (fun i => dualSlope μ g n i + μ i * n) = g := by
  funext i
  simp [dualSlope]

omit [Fintype ι] in
theorem centered_slope_decodes_to_effective_step (d μ g : ι → ℝ) (n : ℝ) :
    centeredSlopeStep d μ (dualSlope μ g n) n = fun i => d i * g i := by
  funext i
  simp [centeredSlopeStep, dualSlope]

theorem centered_bias_decodes_to_effective_step (db : ℝ)
    (d μ g : ι → ℝ) (n : ℝ) :
    effectiveBiasStep μ (centeredSlopeStep d μ (dualSlope μ g n) n)
      (centeredBiasStep db d μ (dualSlope μ g n) n) = db * n := by
  simp [effectiveBiasStep, centeredBiasStep]

theorem whole_step_invariant (db : ℝ) (d μ g : ι → ℝ) (n : ℝ) :
    let u := dualSlope μ g n
    let δ := centeredSlopeStep d μ u n
    (δ, effectiveBiasStep μ δ (centeredBiasStep db d μ u n)) =
      ((fun i => d i * g i), db * n) := by
  exact Prod.ext (centered_slope_decodes_to_effective_step d μ g n)
    (centered_bias_decodes_to_effective_step db d μ g n)

theorem centered_bias_expanded (db : ℝ) (d μ u : ι → ℝ) (n : ℝ) :
    centeredBiasStep db d μ u n =
      diagonalCenteredBias db d μ * n + ∑ i, μ i * d i * u i := by
  unfold centeredBiasStep diagonalCenteredBias centeredSlopeStep
  have h : (∑ i, μ i * (d i * (u i + μ i * n))) =
      ∑ i, (d i * (μ i)^2 * n + μ i * d i * u i) := by
    apply Finset.sum_congr rfl
    intro i hi
    ring
  rw [h, Finset.sum_add_distrib, add_mul, Finset.sum_mul]
  ring

theorem centered_quadratic_is_sum_of_effective_squares (db : ℝ)
    (d μ u : ι → ℝ) (n : ℝ) :
    quadraticInCenteredCoordinates db d μ u n =
      db * n^2 + ∑ i, d i * (u i + μ i * n)^2 := by
  unfold quadraticInCenteredCoordinates centeredBiasStep centeredSlopeStep
  calc
    _ = db * n^2 +
        ∑ i, (u i * (d i * (u i + μ i * n)) + n * (μ i * (d i * (u i + μ i * n)))) := by
      rw [Finset.sum_add_distrib, mul_add, Finset.mul_sum]
      ring
    _ = _ := by
      congr 1
      apply Finset.sum_congr rfl
      intro i hi
      ring

theorem centered_quadratic_nonnegative (db : ℝ) (d μ u : ι → ℝ) (n : ℝ)
    (hb : 0 ≤ db) (hd : ∀ i, 0 ≤ d i) :
    0 ≤ quadraticInCenteredCoordinates db d μ u n := by
  rw [centered_quadratic_is_sum_of_effective_squares]
  exact add_nonneg (mul_nonneg hb (sq_nonneg _))
    (Finset.sum_nonneg fun i _ => mul_nonneg (hd i) (sq_nonneg _))

theorem dropping_off_diagonal_can_invent_effective_bias
    (db : ℝ) (d μ g : ι → ℝ) :
    effectiveBiasStep μ (fun i => d i * dualSlope μ g 0 i)
        (diagonalCenteredBias db d μ * 0) =
      -(∑ i, μ i * (d i * g i)) := by
  simp [effectiveBiasStep, dualSlope]

theorem diagonal_omission_has_nonzero_witness :
    effectiveBiasStep (fun _ : Fin 1 => 2)
        (fun i => 3 * dualSlope (fun _ : Fin 1 => 2) (fun _ => 1) 0 i)
        (diagonalCenteredBias 1 (fun _ : Fin 1 => 3) (fun _ => 2) * 0) = -6 := by
  norm_num [effectiveBiasStep, dualSlope, Finset.sum_const, Finset.card_univ, Fintype.card_fin]

end KAM.AffinePreconditionerCongruence

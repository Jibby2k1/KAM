import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace FiniteStatePrediction

variable {ι κ : Type*}

/-- Weighted squared error splits into a residual and an error between
    predictors when the fitted residual is orthogonal to their difference. -/
theorem weighted_prediction_split (s : Finset ι) (w y fine coarse : ι → ℝ)
    (h : ∑ i ∈ s, w i * ((y i - fine i) * (fine i - coarse i)) = 0) :
    (∑ i ∈ s, w i * (y i - coarse i)^2) =
      (∑ i ∈ s, w i * (y i - fine i)^2) +
      (∑ i ∈ s, w i * (fine i - coarse i)^2) := by
  calc
    _ = ∑ i ∈ s, (w i * (y i - fine i)^2 + w i * (fine i - coarse i)^2
        + 2 * (w i * ((y i - fine i) * (fine i - coarse i)))) := by
          apply Finset.sum_congr rfl
          intro i hi
          ring
    _ = _ := by
      rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, h, mul_zero, add_zero]

/-- A residual that sums to zero in every fine cell is orthogonal to
    every update that is constant in each fine cell. -/
theorem cellwise_orthogonal (cells : Finset κ) (cell : κ → Finset ι)
    (w y : ι → ℝ) (fine coarse : κ → ℝ)
    (h : ∀ c ∈ cells, ∑ i ∈ cell c, w i * (y i - fine c) = 0) :
    (∑ c ∈ cells, ∑ i ∈ cell c, w i * ((y i - fine c) * (fine c - coarse c))) = 0 := by
  apply Finset.sum_eq_zero
  intro c hc
  calc
    _ = ∑ i ∈ cell c, (w i * (y i - fine c)) * (fine c - coarse c) := by
      apply Finset.sum_congr rfl
      intro i hi
      ring
    _ = _ := by rw [← Finset.sum_mul, h c hc, zero_mul]

/-- For exact cell means and nonnegative example weights, refining the
    predictor assignments improves squared error by the squared update. -/
theorem cellwise_error_decrease (cells : Finset κ) (cell : κ → Finset ι)
    (w y : ι → ℝ) (fine coarse : κ → ℝ)
    (h : ∀ c ∈ cells, ∑ i ∈ cell c, w i * (y i - fine c) = 0)
    (hw : ∀ i, 0 ≤ w i) :
    (∑ c ∈ cells, ∑ i ∈ cell c, w i * (y i - fine c)^2) ≤
    ∑ c ∈ cells, ∑ i ∈ cell c, w i * (y i - coarse c)^2 := by
  apply Finset.sum_le_sum
  intro c hc
  have orth : ∑ i ∈ cell c, w i * ((y i - fine c) * (fine c - coarse c)) = 0 := by
    simpa using cellwise_orthogonal {c} cell w y fine coarse (by simpa using h c hc)
  rw [weighted_prediction_split (cell c) w y (fun _ => fine c) (fun _ => coarse c) orth]
  exact le_add_of_nonneg_right (Finset.sum_nonneg (fun i _ => mul_nonneg (hw i) (sq_nonneg _)))

#print axioms weighted_prediction_split
#print axioms cellwise_orthogonal
#print axioms cellwise_error_decrease

end FiniteStatePrediction

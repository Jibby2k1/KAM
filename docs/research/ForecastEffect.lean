import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace KAM.ForecastEffect

variable {Token : Type*}

def expected (support : Finset Token) (forecast effect : Token → ℝ) : ℝ :=
  ∑ i ∈ support, forecast i * effect i

/-- The prediction error separates into forecast error on true effects and
effect error weighted by the learned forecast. -/
theorem split_score_error
    (s : Finset Token) (p q d e : Token → ℝ) :
    expected s q e - expected s p d =
      expected s (fun i => q i - p i) d + expected s q (fun i => e i - d i) := by
  unfold expected
  rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

/-- Forecast error matters where the memory effect is large. -/
theorem forecast_error_bound
    (s : Finset Token) (p q d : Token → ℝ) (M : ℝ)
    (bound : ∀ i ∈ s, |d i| ≤ M) :
    |expected s q d - expected s p d| ≤ M * (∑ i ∈ s, |q i-p i|) := by
  unfold expected
  rw [← Finset.sum_sub_distrib, Finset.mul_sum]
  calc
    |∑ i ∈ s, (q i * d i - p i * d i)| ≤
        ∑ i ∈ s, |q i * d i - p i * d i| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i ∈ s, M * |q i - p i| := by
      apply Finset.sum_le_sum
      intro i hi
      rw [← sub_mul, abs_mul, mul_comm M]
      exact mul_le_mul_of_nonneg_left (bound i hi) (abs_nonneg _)

/-- A large exact margin beats any forecast perturbation inside the certified bound. -/
theorem positive_choice_survives
    (s : Finset Token) (p q d : Token → ℝ) (M : ℝ)
    (bound : ∀ i ∈ s, |d i| ≤ M)
    (gap : M * (∑ i ∈ s, |q i-p i|) < expected s p d) :
    0 < expected s q d := by
  have error := forecast_error_bound s p q d M bound
  have lower := (abs_le.mp error).1
  linarith

end KAM.ForecastEffect

#print axioms KAM.ForecastEffect.split_score_error
#print axioms KAM.ForecastEffect.forecast_error_bound

#print axioms KAM.ForecastEffect.positive_choice_survives

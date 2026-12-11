import Mathlib.Algebra.Order.Ring.Abs
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

namespace RankChartBound

/-- The analytic tanh estimate reduces to this bound when the
denominator is at least 1 + x². -/
theorem reciprocal_term_bound (x denominator : ℝ)
    (h : 1 + x ^ 2 ≤ denominator) :
    |x| / denominator ≤ 1 / 2 := by
  have hd : 0 < denominator := by
    nlinarith [sq_nonneg x]
  apply (div_le_iff₀ hd).mpr
  have square : |x| ^ 2 = x ^ 2 := sq_abs x
  nlinarith [sq_nonneg (|x| - 1)]

/-- Any multiplier whose absolute derivative correction is bounded by
3/2 has a positive transformed derivative for gains below 2/3. -/
theorem positive_chart_derivative (gain correction : ℝ)
    (g : |gain| < 2 / 3) (c : |correction| ≤ 3 / 2) :
    0 < 1 + gain * correction := by
  have upper : |gain| * |correction| < 1 := by
    calc
      _ ≤ |gain| * (3 / 2) := mul_le_mul_of_nonneg_left c (abs_nonneg _)
      _ < 1 := by linarith
  rw [← abs_mul] at upper
  linarith [neg_abs_le (gain * correction)]

end RankChartBound

#print axioms RankChartBound.reciprocal_term_bound
#print axioms RankChartBound.positive_chart_derivative

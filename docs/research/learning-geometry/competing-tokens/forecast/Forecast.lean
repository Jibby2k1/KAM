import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
namespace Forecast

/-- Any common prediction is subject to an unavoidable absolute-error sum. -/
theorem pairFloor (a b p : ℝ) : |a-b| ≤ |a-p| + |b-p| := by
  rw [show a-b = (a-p)+(p-b) by ring]
  exact (abs_add_le _ _).trans_eq (by rw [abs_sub_comm p b])

theorem attained (a b : ℝ) : |a-a| + |b-a| = |a-b| := by
  rw [sub_self, abs_zero, zero_add, abs_sub_comm]

/-- Break the floor only by picking the right order. -/
theorem order (a b p q : ℝ) (h : a > b) (win : |a-p| + |b-q| < |a-b|) : p > q := by
  rw [abs_of_pos (sub_pos.mpr h)] at win
  linarith [le_abs_self (a-p), neg_le_abs (b-q)]

theorem robust (a b p q : ℝ) (e : ℝ)
    (eps : 2 * e < a-b) (hp : |a-p| ≤ e) (hq : |b-q| ≤ e) : p > q := by
  linarith [le_abs_self (a-p), neg_le_abs (b-q)]
end Forecast
#print axioms Forecast.pairFloor
#print axioms Forecast.attained
#print axioms Forecast.order
#print axioms Forecast.robust

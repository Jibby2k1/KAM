import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Ring

open scoped BigOperators

namespace BackoffSlope

noncomputable def gain (r t : ℝ) : ℝ := Real.log (1+t*(r-1))

/-- The derivative at zero is the independent-to-hard probability ratio minus one. -/
theorem initial_slope (r : ℝ) :
    HasDerivAt (gain r) (r-1) 0 := by
  have lin : HasDerivAt (fun y : ℝ => y * (r-1)) (r-1) 0 := by
    simpa only [id_eq, one_mul] using (hasDerivAt_id (0 : ℝ)).mul_const (r-1)
  have step : HasDerivAt (fun y : ℝ => 1+y*(r-1)) (r-1) 0 := by
    simpa only [zero_add] using (hasDerivAt_const (0 : ℝ) (1 : ℝ)).add lin
  simpa only [gain, zero_mul, add_zero, div_one] using
    step.log (by simp : (1+(0 : ℝ)*(r-1)) ≠ 0)

/-- A finite-dose gain is bounded above by the initial slope times the dose. -/
theorem tangent_bound (r t : ℝ) (h : 0 < 1+t*(r-1)) :
    gain r t ≤ t*(r-1) := by
  unfold gain
  calc
    Real.log (1+t*(r-1)) ≤ (1+t*(r-1))-1 := Real.log_le_sub_one_of_pos h
    _ = t*(r-1) := by ring

/-- On a fixed finite collection, a nonpositive total initial slope
    rules out a positive gain at every nonnegative admissible dose. -/
theorem no_gain_from_nonpositive_slope (n : ℕ) (r : Fin n → ℝ) (t : ℝ)
    (ht : 0 ≤ t) (h : ∀ i, 0 < 1+t*(r i-1))
    (slope : ∑ i, (r i-1) ≤ 0) : ∑ i, gain (r i) t ≤ 0 := by
  calc
    ∑ i, gain (r i) t ≤ ∑ i, t*(r i-1) := Finset.sum_le_sum fun i _ => tangent_bound (r i) t (h i)
    _ = t * ∑ i, (r i-1) := by rw [Finset.mul_sum]
    _ ≤ 0 := mul_nonpos_of_nonneg_of_nonpos ht slope

#print axioms initial_slope
#print axioms tangent_bound
#print axioms no_gain_from_nonpositive_slope

end BackoffSlope

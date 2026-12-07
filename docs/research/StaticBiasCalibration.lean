import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Tactic.Ring

open scoped BigOperators
open Finset

namespace StaticBiasCalibration

variable {V : Type*} [Fintype V]

noncomputable def meanShift (p b : V → ℝ) : ℝ :=
  ∑ i, p i * b i

noncomputable def partition (p b : V → ℝ) : ℝ :=
  ∑ i, p i * Real.exp (b i)

/-- The log partition increase exceeds its linear approximation. -/
theorem center_penalty_nonnegative (p b : V → ℝ)
    (hp : ∀ i, 0 ≤ p i) (hn : ∑ i, p i = 1) :
    0 ≤ Real.log (partition p b) - meanShift p b := by
  let m := meanShift p b
  have hcenter : ∑ i, p i * (b i - m + 1) = 1 := by
    calc
      _ = ∑ i, (p i * b i - p i * m + p i) := by
        apply sum_congr rfl
        intro i _
        ring
      _ = 1 := by
        rw [sum_add_distrib, sum_sub_distrib, ← sum_mul, hn]
        change m - 1 * m + 1 = 1
        ring
  have hbound : 1 ≤ ∑ i, p i * Real.exp (b i - m) := by
    rw [← hcenter]
    exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_left
      (by simpa [add_comm] using Real.add_one_le_exp (b i - m)) (hp i)
  have hdivide : (∑ i, p i * Real.exp (b i - m)) = partition p b / Real.exp m := by
    unfold partition
    simp_rw [Real.exp_sub, ← mul_div_assoc, sum_div]
  rw [hdivide] at hbound
  have hexp : Real.exp m ≤ partition p b := by
    simpa using (le_div_iff₀ (Real.exp_pos m)).mp hbound
  have hz : 0 < partition p b := lt_of_lt_of_le (Real.exp_pos m) hexp
  exact sub_nonneg.mpr ((Real.le_log_iff_exp_le hz).2 hexp)

/-- Exact target log-loss gain for a normalized exponential bias. -/
theorem target_gain (p b : V → ℝ) (y : V) (hy : 0 < p y)
    (hz : 0 < partition p b) :
    Real.log (p y * Real.exp (b y) / partition p b) - Real.log (p y) =
      (b y - meanShift p b) - (Real.log (partition p b) - meanShift p b) := by
  rw [Real.log_div (mul_ne_zero hy.ne' (Real.exp_pos _).ne') hz.ne',
    Real.log_mul hy.ne' (Real.exp_pos _).ne', Real.log_exp]
  ring

end StaticBiasCalibration

#print axioms StaticBiasCalibration.center_penalty_nonnegative
#print axioms StaticBiasCalibration.target_gain

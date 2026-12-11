import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace GateScore

/-- With labels drawn from the base distribution, the expected
    zero-dose slope cancels exactly for any normalized alternative. -/
theorem calibrated_slope_zero {ι : Type*} (s : Finset ι) (p q : ι → ℝ)
    (positive : ∀ i ∈ s, 0 < p i)
    (equalMass : (∑ i ∈ s, p i) = ∑ i ∈ s, q i) :
    (∑ i ∈ s, p i * (q i / p i - 1)) = 0 := by
  calc
    (∑ i ∈ s, p i * (q i / p i - 1)) = ∑ i ∈ s, (q i - p i) := by
      apply Finset.sum_congr rfl
      intro i hi
      field_simp [(positive i hi).ne']
    _ = 0 := by rw [Finset.sum_sub_distrib, equalMass, sub_self]

/-- The expected log-score gain is nonpositive under a calibrated
    baseline. Any gate gain needs evidence of conditional miscalibration. -/
theorem calibrated_log_gain {ι : Type*} (s : Finset ι) (p m : ι → ℝ)
    (hp : ∀ i ∈ s, 0 < p i) (hm : ∀ i ∈ s, 0 < m i)
    (equalMass : (∑ i ∈ s, p i) = ∑ i ∈ s, m i) :
    (∑ i ∈ s, p i * Real.log (m i / p i)) ≤ 0 := by
  calc
    (∑ i ∈ s, p i * Real.log (m i / p i)) ≤
        ∑ i ∈ s, p i * (m i / p i - 1) := by
      apply Finset.sum_le_sum
      intro i hi
      exact mul_le_mul_of_nonneg_left
        (Real.log_le_sub_one_of_pos (div_pos (hm i hi) (hp i hi))) (hp i hi).le
    _ = 0 := calibrated_slope_zero s p m hp equalMass

end GateScore

#print axioms GateScore.calibrated_slope_zero
#print axioms GateScore.calibrated_log_gain

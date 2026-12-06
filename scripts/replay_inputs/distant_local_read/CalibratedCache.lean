import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.FieldSimp

open scoped BigOperators

namespace CalibratedCache

/-- If the local predictor is the true conditional law, any other
normalized distribution has nonpositive expected log gain under it. -/
theorem no_gain_at_true_local {ι : Type*} (s : Finset ι)
    (p q : ι → ℝ) (hp : ∀ i ∈ s, 0 < p i) (hq : ∀ i ∈ s, 0 < q i)
    (total : ∑ i ∈ s, p i = ∑ i ∈ s, q i) :
    ∑ i ∈ s, p i * Real.log (q i / p i) ≤ 0 := by
  calc
    _ ≤ ∑ i ∈ s, p i * (q i / p i - 1) := by
      apply Finset.sum_le_sum
      intro i hi
      apply mul_le_mul_of_nonneg_left _ (hp i hi).le
      exact Real.log_le_sub_one_of_pos (div_pos (hq i hi) (hp i hi))
    _ = ∑ i ∈ s, (q i - p i) := by
      apply Finset.sum_congr rfl
      intro i hi
      field_simp [(hp i hi).ne']
    _ = 0 := by
      rw [Finset.sum_sub_distrib, total, sub_self]

end CalibratedCache

#print axioms CalibratedCache.no_gain_at_true_local

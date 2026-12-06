import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic

open scoped BigOperators

namespace FrozenCacheKLBudget

variable {ι : Type*}

/-- A pointwise probability floor bounds expected log loss under the original distribution. -/
theorem kl_le_of_floor (s : Finset ι) (p q : ι → ℝ) (floor : ℝ)
    (hf : 0 < floor) (hp : ∀ i ∈ s, 0 < p i)
    (norm : ∑ i ∈ s, p i = 1)
    (h : ∀ i ∈ s, floor * p i ≤ q i) :
    (∑ i ∈ s, p i * Real.log (p i / q i)) ≤ Real.log (1 / floor) := by
  calc
    _ ≤ ∑ i ∈ s, p i * Real.log (1 / floor) := by
      apply Finset.sum_le_sum
      intro i hi
      have hq := lt_of_lt_of_le (mul_pos hf (hp i hi)) (h i hi)
      apply mul_le_mul_of_nonneg_left _ (hp i hi).le
      apply Real.strictMonoOn_log.monotoneOn
      · exact div_pos (hp i hi) hq
      · exact div_pos zero_lt_one hf
      · exact (div_le_div_iff₀ hq hf).mpr (by simpa [mul_comm] using h i hi)
    _ = _ := by rw [← Finset.sum_mul, norm, one_mul]

/-- The bound holds with an arbitrary nonnegative cache distribution and any shared mass below one. -/
theorem mixture_kl_le (s : Finset ι) (p r : ι → ℝ) (mass : ℝ)
    (hm : 0 ≤ mass) (hlt : mass < 1)
    (hp : ∀ i ∈ s, 0 < p i) (hr : ∀ i ∈ s, 0 ≤ r i)
    (norm : ∑ i ∈ s, p i = 1) :
    (∑ i ∈ s, p i * Real.log (p i / ((1 - mass) * p i + mass * r i))) ≤
      Real.log (1 / (1 - mass)) := by
  apply kl_le_of_floor s p _ (1 - mass) (sub_pos.mpr hlt) hp norm
  intro i hi
  exact le_add_of_nonneg_right (mul_nonneg hm (hr i hi))

#print axioms kl_le_of_floor
#print axioms mixture_kl_le

end FrozenCacheKLBudget

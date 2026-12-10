import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace KAM.TopKTargetMass

/-- If a size-k shortlist ranks ahead of every target record and
misses them all, a normalized probability distribution assigns the
m target records at most m / (m + k) total mass. -/
theorem missBoundsTargetMass
    {I : Type*} [DecidableEq I] (bank shortlist targets : Finset I)
    (w : I → ℝ) (nonnegative : ∀ i, 0 ≤ w i)
    (normalized : ∑ i ∈ bank, w i = 1)
    (shortInBank : shortlist ⊆ bank) (targetInBank : targets ⊆ bank)
    (miss : Disjoint shortlist targets)
    (ranked : ∀ i ∈ targets, ∀ j ∈ shortlist, w i ≤ w j)
    (nonempty : 0 < shortlist.card) :
    (∑ i ∈ targets, w i) ≤ (targets.card : ℝ) / (targets.card + shortlist.card : ℝ) := by
  have hk : 0 < (shortlist.card : ℝ) := by exact_mod_cast nonempty
  have hm : 0 ≤ (targets.card : ℝ) := Nat.cast_nonneg _
  have pointwise i (hi : i ∈ targets) :
      (shortlist.card : ℝ) * w i ≤ ∑ j ∈ shortlist, w j := by
    simpa [nsmul_eq_mul] using Finset.sum_le_sum (fun j hj => ranked i hi j hj)
  have cross :
      (shortlist.card : ℝ) * (∑ i ∈ targets, w i) ≤
        (targets.card : ℝ) * (∑ j ∈ shortlist, w j) := by
    simpa [Finset.mul_sum, nsmul_eq_mul] using Finset.sum_le_sum pointwise
  have budget : (∑ j ∈ shortlist, w j) + (∑ i ∈ targets, w i) ≤ 1 := by
    rw [← Finset.sum_union miss, ← normalized]
    exact Finset.sum_le_sum_of_subset_of_nonneg
      (Finset.union_subset shortInBank targetInBank) (fun i _ _ => nonnegative i)
  apply (le_div_iff₀ (add_pos_of_nonneg_of_pos hm hk)).2
  have scaled := mul_le_mul_of_nonneg_left budget hm
  rw [mul_add, mul_one] at scaled
  rw [mul_add, mul_comm _ (targets.card : ℝ), mul_comm _ (shortlist.card : ℝ)]
  linarith

end KAM.TopKTargetMass

#print axioms KAM.TopKTargetMass.missBoundsTargetMass

import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace KAM.FacilityMarginal

/-- Improvement at one target record when adding a prototype. -/
noncomputable def gain (covered candidate : ℝ) : ℝ := max covered candidate - covered

theorem gain_eq (covered candidate : ℝ) :
    gain covered candidate = max 0 (candidate - covered) := by
  unfold gain
  by_cases h : covered ≤ candidate
  · rw [max_eq_right h, max_eq_right (sub_nonneg.mpr h)]
  · have h' := le_of_not_ge h
    rw [max_eq_left h', max_eq_left (sub_nonpos.mpr h'), sub_self]

theorem nonnegative (covered candidate : ℝ) : 0 ≤ gain covered candidate := by
  rw [gain_eq]
  exact le_max_left _ _

/-- Better existing coverage can only reduce the same candidate's
marginal improvement. This remains true after weighting and summing. -/
theorem diminishing (covered improved candidate : ℝ) (h : covered ≤ improved) :
    gain improved candidate ≤ gain covered candidate := by
  rw [gain_eq, gain_eq]
  exact max_le_max le_rfl (sub_le_sub_left h _)

theorem summed_diminishing {I : Type*} (records : Finset I)
    (before after candidate importance : I → ℝ)
    (covers : ∀ i ∈ records, before i ≤ after i)
    (positive : ∀ i ∈ records, 0 ≤ importance i) :
    ∑ i ∈ records, importance i * gain (after i) (candidate i) ≤
      ∑ i ∈ records, importance i * gain (before i) (candidate i) := by
  apply Finset.sum_le_sum
  intro i hi
  exact mul_le_mul_of_nonneg_left (diminishing _ _ _ (covers i hi)) (positive i hi)

end KAM.FacilityMarginal

#print axioms KAM.FacilityMarginal.nonnegative
#print axioms KAM.FacilityMarginal.summed_diminishing

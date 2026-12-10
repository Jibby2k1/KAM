import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith

open scoped BigOperators

namespace CalibrationSubspaceEnergy

/-- If occupation weights lie in [0,1] and have the same mass as a
threshold-selected set, the selected set maximizes the weighted energy.
Ties can appear on either side of the cutoff. -/
theorem threshold_maximizes_energy {ι : Type*} [DecidableEq ι]
    (indices high : Finset ι) (energy weight : ι → ℝ) (cut : ℝ)
    (lowWeight : ∀ i ∈ indices, 0 ≤ weight i)
    (highWeight : ∀ i ∈ indices, weight i ≤ 1)
    (above : ∀ i ∈ indices, i ∈ high → cut ≤ energy i)
    (below : ∀ i ∈ indices, i ∉ high → energy i ≤ cut)
    (mass : (∑ i ∈ indices, weight i) =
      ∑ i ∈ indices, if i ∈ high then (1 : ℝ) else 0) :
    (∑ i ∈ indices, weight i * energy i) ≤
      ∑ i ∈ indices, (if i ∈ high then (1 : ℝ) else 0) * energy i := by
  have h : (∑ i ∈ indices, weight i * (energy i - cut)) ≤
      ∑ i ∈ indices, (if i ∈ high then (1 : ℝ) else 0) * (energy i - cut) := by
    apply Finset.sum_le_sum
    intro i hi
    by_cases mem : i ∈ high
    · rw [if_pos mem]
      exact mul_le_mul_of_nonneg_right (highWeight i hi) (sub_nonneg.mpr (above i hi mem))
    · rw [if_neg mem]
      exact mul_le_mul_of_nonpos_right (lowWeight i hi) (sub_nonpos.mpr (below i hi mem))
  simpa only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, mass,
    sub_le_sub_iff_right] using h

end CalibrationSubspaceEnergy

#print axioms CalibrationSubspaceEnergy.threshold_maximizes_energy

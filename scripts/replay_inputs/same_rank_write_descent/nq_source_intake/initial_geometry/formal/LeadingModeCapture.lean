import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith

namespace LeadingModeCapture

open scoped BigOperators

theorem leading_capture_lower_bound
    (mass lead tail : ℝ) (positive : 0 < mass) (tailCap : tail ≤ 1 - mass) :
    1 - (1 - (mass * lead + tail)) / mass ≤ lead := by
  have h : (1 - lead) * mass ≤ 1 - (mass * lead + tail) := by
    nlinarith [tailCap]
  have bound := (le_div_iff₀ positive).mpr h
  linarith

theorem weighted_tail_bound {ι : Type*} (modes : Finset ι) (weight capture : ι → ℝ)
    (nonnegative : ∀ i ∈ modes, 0 ≤ weight i) (unitCap : ∀ i ∈ modes, capture i ≤ 1) :
    ∑ i ∈ modes, weight i * capture i ≤ ∑ i ∈ modes, weight i := by
  apply Finset.sum_le_sum
  intro i hi
  simpa using mul_le_mul_of_nonneg_left (unitCap i hi) (nonnegative i hi)

theorem observed_energy_implies_leading_capture {ι : Type*} (modes : Finset ι)
    (weight capture : ι → ℝ) (mass lead observed : ℝ)
    (positive : 0 < mass) (nonnegative : ∀ i ∈ modes, 0 ≤ weight i)
    (unitCap : ∀ i ∈ modes, capture i ≤ 1)
    (totalWeight : (∑ i ∈ modes, weight i) = 1 - mass)
    (observedTotal : observed = mass * lead + ∑ i ∈ modes, weight i * capture i) :
    1 - (1 - observed) / mass ≤ lead := by
  rw [observedTotal]
  apply leading_capture_lower_bound mass lead _ positive
  rw [← totalWeight]
  exact weighted_tail_bound modes weight capture nonnegative unitCap

#print axioms leading_capture_lower_bound
#print axioms weighted_tail_bound
#print axioms observed_energy_implies_leading_capture

end LeadingModeCapture
